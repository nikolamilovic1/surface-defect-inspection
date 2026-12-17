"""Chart for the README: latency of one image on each device and precision of this laptop.

    python scripts/edge_chart.py runs/unet-r18/edge --out docs/edge_latency.png

Reads the JSON files of `sdi.edge benchmark` (host CPU and the OpenVINO container) and draws
the median latency as grouped horizontal bars: one group per device, one bar per precision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
PRECISIONS = {"FP32": "#257de0", "FP16": "#f47230", "INT8": "#00b894"}  # validated categorical slots 1-3
GROUPS = [  # top to bottom
    ("CPU · ONNX Runtime", "onnxruntime", "CPU"),
    ("CPU · OpenVINO", "openvino", "CPU"),
    ("Integrated GPU · OpenVINO", "openvino", "GPU"),
    ("NPU · OpenVINO", "openvino", "NPU"),
]
BAR, GAP, GROUP_GAP = 0.26, 0.03, 0.5  # in data units along y


def rounded_bar(ax, y, length, height, color, radius_px=6.0):
    """A bar with rounded corners at its data end and a square baseline, as one path (no seams).
    The corner radius is set in pixels, so the axes limits must already be final."""
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = min(radius_px * (x1 - x0) / bbox.width, length / 2)
    ry = min(radius_px * (y1 - y0) / bbox.height, height / 2)
    right, top = length, y + height
    vertices = [(0, y), (right - rx, y), (right, y), (right, y + ry), (right, top - ry), (right, top),
                (right - rx, top), (0, top), (0, y)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3,
             MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="folder with the benchmark JSON files")
    parser.add_argument("--out", default="docs/edge_latency.png")
    args = parser.parse_args(argv)

    rows = [r for f in sorted(Path(args.results).glob("*.json")) if f.name != "qualcomm.json"
            for r in json.loads(f.read_text()) if "p50_ms" in r]
    latency = {(r["runtime"], r["device"], r["precision"]): r["p50_ms"] for r in rows}

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    # Lay the bars out first, so the limits are final before the rounded corners are sized in pixels.
    bars, ticks, labels, y = [], [], [], 0.0
    for name, runtime, device in reversed(GROUPS):
        present = [p for p in PRECISIONS if (runtime, device, p) in latency]
        top = y + len(present) * (BAR + GAP) - GAP
        for i, precision in enumerate(reversed(present)):
            bars.append((y + i * (BAR + GAP), latency[(runtime, device, precision)], PRECISIONS[precision]))
        ticks.append((y + top) / 2)
        labels.append(name)
        y = top + GROUP_GAP
    ax.set_yticks(ticks, labels, fontsize=9, color=TEXT)
    ax.set_ylim(-0.25, y - GROUP_GAP + 0.25)
    ax.set_xlim(0, max(latency.values()) * 1.15)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.8, bottom=0.22)
    for bar_y, value, color in bars:
        rounded_bar(ax, bar_y, value, BAR, color)
        ax.text(value + 1.2, bar_y + BAR / 2, f"{value:.1f} ms", va="center", ha="left", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Median latency per image (ms), lower is faster", fontsize=9, color=TEXT_2)
    ax.tick_params(axis="x", colors=TEXT_2, labelsize=8.5, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none") for c in PRECISIONS.values()]
    ax.legend(handles, PRECISIONS.keys(), ncol=3, frameon=False, fontsize=8.5, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), handlelength=1.2, labelcolor=TEXT)
    fig.text(0.01, 0.975, "Latency of one 672 × 256 image on one laptop (Intel Core Ultra 7 355)",
             fontsize=11, color=TEXT, weight="bold", va="top")
    fig.text(0.01, 0.925, "U-Net with a ResNet-18 encoder, median of 100 runs, batch of one.",
             fontsize=8.5, color=TEXT_2, va="top")
    fig.text(0.01, 0.02, "FP32 and FP16 find the same test defects as PyTorch, with the same median errors. INT8 finds\n"
             "1 fewer of 119 defects and adds 0.05-0.07 mm to the median length error.", fontsize=8, color=TEXT_2, va="bottom")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
