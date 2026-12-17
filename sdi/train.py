"""Train a defect segmentation model on KolektorSDD2.

    python -m sdi.train --data data/KolektorSDD2 --out runs/unet-r18

Runs unchanged as an Amazon SageMaker training job: there the data comes from the
SM_CHANNEL_TRAIN folder and the model must end up in SM_MODEL_DIR, which SageMaker copies to S3.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from sdi.data import DefectDataset, index_split, train_augmentation, train_val_split
from sdi.model import DiceFocalLoss, build_model


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=os.environ.get("SM_CHANNEL_TRAIN", "data/KolektorSDD2"))
    parser.add_argument("--out", default=os.environ.get("SM_MODEL_DIR", "runs/latest"))
    parser.add_argument("--architecture", default="unet", choices=["unet", "deeplabv3plus"])
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--no-pretrained", action="store_true", help="random encoder weights (tests, offline runs)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epoch-size", type=int, default=480, help="images drawn per epoch")
    parser.add_argument("--positive-fraction", type=float, default=0.5, help="expected share of defective images per epoch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch; 0 keeps its default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N images of each split (smoke tests)")
    return parser.parse_args(argv)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def balanced_sampler(defective: list[bool], positive_fraction: float, num_samples: int, seed: int) -> WeightedRandomSampler:
    """Draw defective images with probability `positive_fraction`, although they are only ~10% of the data."""
    n_pos = sum(defective)
    n_neg = len(defective) - n_pos
    if n_pos == 0 or n_neg == 0:
        weights = [1.0] * len(defective)
    else:
        weights = [positive_fraction / n_pos if d else (1 - positive_fraction) / n_neg for d in defective]
    return WeightedRandomSampler(weights, num_samples, replacement=True, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> list[tuple[np.ndarray, np.ndarray]]:
    """(probability map, label mask) per image, cropped back to the original size."""
    model.eval()
    results = []
    for x, y, heights, widths in loader:
        probs = torch.sigmoid(model(x.to(device))).float().cpu().numpy()[:, 0]
        for prob, mask, h, w in zip(probs, y.numpy()[:, 0], heights.tolist(), widths.tolist()):
            results.append((prob[:h, :w], mask[:h, :w].astype(np.uint8)))
    return results


def validation_metrics(results: list[tuple[np.ndarray, np.ndarray]], threshold: float = 0.5) -> dict[str, float]:
    """Dice over all pixels of all images (false alarms on clean images lower it), and the average
    precision of telling defective images apart, scored by their highest pixel probability."""
    inter = total = 0.0
    scores, labels = [], []
    for prob, mask in results:
        pred = prob >= threshold
        inter += np.logical_and(pred, mask > 0).sum()
        total += pred.sum() + (mask > 0).sum()
        scores.append(float(prob.max()))
        labels.append(int(mask.any()))
    return {
        "dice": float(2 * inter / total) if total else 1.0,
        "image_ap": float(average_precision_score(labels, scores)) if 0 < sum(labels) < len(labels) else float("nan"),
    }


def main(argv=None) -> dict:
    args = parse_args(argv)
    seed_everything(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_samples, val_samples = train_val_split(index_split(Path(args.data) / "train"), seed=args.seed)
    if args.limit:
        train_samples, val_samples = train_samples[: args.limit], val_samples[: args.limit]
    print(f"train {len(train_samples)} images ({sum(s.defective for s in train_samples)} defective), "
          f"val {len(val_samples)} ({sum(s.defective for s in val_samples)} defective), device {device}", flush=True)

    train_loader = DataLoader(
        DefectDataset(train_samples, train_augmentation()),
        batch_size=args.batch_size,
        sampler=balanced_sampler([s.defective for s in train_samples], args.positive_fraction, args.epoch_size, args.seed),
        num_workers=args.workers,
        drop_last=True,
    )
    val_loader = DataLoader(DefectDataset(val_samples), batch_size=args.batch_size, num_workers=args.workers)

    model = build_model(args.architecture, args.encoder, pretrained=not args.no_pretrained).to(device)
    loss_fn = DiceFocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        losses = []
        for x, y, _, _ in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        metrics = validation_metrics(predict(model, val_loader, device))
        record = {"epoch": epoch, "loss": float(np.mean(losses)), **metrics, "seconds": round(time.perf_counter() - started, 1)}
        history.append(record)
        improved = metrics["dice"] > best  # higher validation Dice is better
        if improved:
            best = metrics["dice"]
            torch.save({"state_dict": model.state_dict(), "config": vars(args), "epoch": epoch, "val": metrics}, out / "model.pt")
        print(json.dumps(record) + ("  <- best" if improved else ""), flush=True)

    (out / "history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_dice": best, "history": history}


if __name__ == "__main__":
    main()
