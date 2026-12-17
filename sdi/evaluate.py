"""Evaluate a trained model on the test set against the inspectors' masks.

    python -m sdi.evaluate --checkpoint runs/unet-r18/model.pt --data data/KolektorSDD2 --out runs/unet-r18

Reports what an inspection platform is judged on:
- pixels: Dice and IoU over all test pixels, and Dice per defective image;
- images: does the model tell defective parts from good ones (AUROC, average precision);
- defects: found, missed and false alarms, and how far the measured size and position are off;
- panel grade: agreement of a severity grade from predicted vs labelled defect area (Cohen's kappa).
Each headline number gets a 95% bootstrap interval over test images. Outlines are drawn at
probability 0.5; a region counts as a defect only if its highest probability reaches `min_peak`,
which is chosen on the validation split, never on the test set: the strictest value that removes
false alarms without missing any defect found without it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sdi.data import DefectDataset, index_split, load_pair, train_val_split
from sdi.model import build_model
from sdi.report import DEFAULT_MM_PER_PX, bootstrap, by_min_peak, choose_min_peak, grade_thresholds, per_image_records, summarize
from sdi.train import predict


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/KolektorSDD2")
    parser.add_argument("--out", default=None, help="folder for test_metrics.json (default: next to the checkpoint)")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--mm-per-px", type=float, default=DEFAULT_MM_PER_PX)
    parser.add_argument("--threshold", type=float, default=0.5, help="probability at which outlines are drawn")
    parser.add_argument("--min-peak", default="val", help="a region is a defect only if its highest probability reaches this; 'val': chosen on the validation split")
    parser.add_argument("--min-area-px", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["architecture"], config["encoder"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_samples, val_samples = train_val_split(index_split(Path(args.data) / "train"), seed=config["seed"])
    samples = val_samples if args.split == "val" else index_split(Path(args.data) / "test")
    if args.limit:
        samples = samples[: args.limit]
    thresholds = grade_thresholds([load_pair(s)[1] for s in train_samples if s.defective], args.mm_per_px)
    def run(split_samples):
        return predict(model, DataLoader(DefectDataset(split_samples), batch_size=8, num_workers=args.workers), device)

    if args.min_peak == "val":
        min_peak, val_table = choose_min_peak(run(val_samples), args.mm_per_px, args.min_area_px, thresholds, args.threshold)
    else:
        min_peak, val_table = float(args.min_peak), None
    results = run(samples)
    records = per_image_records(results, args.mm_per_px, args.threshold, args.min_area_px, thresholds, min_peak)
    summary = summarize(records)
    intervals = bootstrap(records, ["dice", "image_ap", "defect_f1", "grade_kappa"])
    report = {
        "split": args.split,
        "images": len(records),
        "defective_images": sum(r["defective"] for r in records),
        "mm_per_px": args.mm_per_px,
        "threshold": args.threshold,
        "min_peak": min_peak,
        "validation_by_min_peak": val_table,
        # The trade-off on test at every region confidence, for the README; nothing is chosen from it.
        "test_by_min_peak": by_min_peak(results, args.mm_per_px, args.min_area_px, thresholds, args.threshold),
        "grade_thresholds_mm2": thresholds,
        "metrics": summary,
        "ci95": intervals,
        "checkpoint_epoch": checkpoint["epoch"],
        "config": config,
    }
    out = Path(args.out) if args.out else Path(args.checkpoint).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.split}_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"threshold": args.threshold, "min_peak": min_peak, "metrics": summary, "ci95": intervals}, indent=2))
    return report


if __name__ == "__main__":
    main()
