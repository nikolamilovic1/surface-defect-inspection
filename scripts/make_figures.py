"""Figure for the README: test images with the inspectors' outline, the model's outline and its measurements.

    python scripts/make_figures.py --checkpoint runs/unet-r18/model.pt --out docs

Writes docs/examples.png: defective test images ranked by the model's per-image Dice (best,
25th percentile, median, worst) plus the good part the model is most wrong about, so the figure
shows failures too. Green: the inspectors' mask. Red: the model, with each defect's length x
width in mm. Masks use the same outline threshold and region confidence as sdi.evaluate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdi.data import DefectDataset, index_split, load_pair  # noqa: E402
from sdi.measure import label_defects, measure_region, predicted_mask  # noqa: E402
from sdi.metrics import dice  # noqa: E402
from sdi.model import build_model  # noqa: E402
from sdi.report import DEFAULT_MM_PER_PX  # noqa: E402
from sdi.train import predict  # noqa: E402

INSPECTORS, MODEL = (40, 200, 40), (235, 50, 50)  # RGB


def overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray, mm_per_px: float) -> np.ndarray:
    """Both outlines on the image, and each predicted defect's size in mm next to it, kept inside the image."""
    canvas = image.copy()
    for mask, color in ((gt, INSPECTORS), (pred, MODEL)):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, color, 2)
    height, width = canvas.shape[:2]
    labels, ids = label_defects(pred)
    for i in ids:
        region = labels == i
        defect = measure_region(region, mm_per_px)
        ys, xs = np.nonzero(region)
        text = f"{defect.length_mm:.1f} x {defect.width_mm:.1f} mm"
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x = int(np.clip(xs.min(), 2, width - text_w - 2))
        y = int(ys.min()) - 6 if ys.min() - 6 - text_h >= 0 else min(int(ys.max()) + text_h + 6, height - 2)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MODEL, 1, cv2.LINE_AA)
    return canvas


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/KolektorSDD2")
    parser.add_argument("--out", default="docs")
    parser.add_argument("--mm-per-px", type=float, default=DEFAULT_MM_PER_PX)
    args = parser.parse_args(argv)
    metrics_file = Path(args.checkpoint).parent / "test_metrics.json"
    chosen = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    threshold, min_peak = chosen.get("threshold", 0.5), chosen.get("min_peak", 0.0)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"]["architecture"], ckpt["config"]["encoder"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    test = index_split(Path(args.data) / "test")
    results = predict(model, DataLoader(DefectDataset(test), batch_size=8, num_workers=4), torch.device("cpu"))
    masks = [predicted_mask(p, threshold, min_peak) for p, _ in results]

    defective = sorted(((dice(masks[i], m), i) for i, (_, m) in enumerate(results) if m.any()), reverse=True)
    n = len(defective)
    picks = [
        ("Best", defective[0]),
        ("25th percentile", defective[n // 4]),
        ("Median", defective[n // 2]),
        ("Worst", defective[-1]),
    ]
    good = [i for i, (_, m) in enumerate(results) if not m.any()]
    worst_good = max(good, key=lambda i: masks[i].sum())

    fig, axes = plt.subplots(1, 5, figsize=(11, 6.2), dpi=130)
    panels = [(f"{name}\nDice {score:.2f}", i) for name, (score, i) in picks]
    panels.append(("Worst false alarm\n(a good part)", worst_good))
    for ax, (title, i) in zip(axes, panels):
        image, gt = load_pair(test[i])
        ax.imshow(overlay(image, gt, masks[i], args.mm_per_px))
        ax.set_title(title, fontsize=10, color="#191919")
        ax.axis("off")
    handles = [Line2D([], [], color=np.array(c) / 255, linewidth=2.5) for c in (INSPECTORS, MODEL)]
    fig.legend(handles, ["Inspectors' outline", "Model's outline and size"], loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle(f"Test images ranked by the model's Dice ({n} defective test images)", fontsize=12, color="#191919", weight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.08, wspace=0.05)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "examples.png", facecolor="#ffffff")
    print(out / "examples.png", [test[i].id for _, i in panels])


if __name__ == "__main__":
    main()
