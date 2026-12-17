"""Markdown tables for the README from the result files of a run.

    python scripts/results_tables.py runs/unet-r18

Reads test_metrics.json (from sdi.evaluate) and every JSON file in edge/ (from sdi.edge benchmark
and sdi.qualcomm) and prints the tables, so the README numbers can be regenerated, not retyped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TEST_ROWS = [
    ("Pixels", "Dice, all test images", "dice", "{:.3f}"),
    ("Pixels", "IoU, all test images", "iou", "{:.3f}"),
    ("Pixels", "Dice, mean per defective image", "dice_per_defective_image", "{:.3f}"),
    ("Images", "AUROC, defective vs good", "image_auroc", "{:.3f}"),
    ("Images", "Average precision", "image_ap", "{:.3f}"),
    ("Defects", "Precision (reported defects that are real)", "defect_precision", "{:.3f}"),
    ("Defects", "Recall (real defects found)", "defect_recall", "{:.3f}"),
    ("Defects", "F1", "defect_f1", "{:.3f}"),
    ("Measurement", "Median area error", "median_abs_area_error_mm2", "{:.2f} mm²"),
    ("Measurement", "Median relative area error", "median_abs_area_error_rel", "{:.0%}"),
    ("Measurement", "Median length error", "median_abs_length_error_mm", "{:.2f} mm"),
    ("Measurement", "Median position error (centroid)", "median_position_error_mm", "{:.2f} mm"),
    ("Grade", "Cohen's kappa, quadratic weights", "grade_kappa", "{:.3f}"),
]


def test_table(report: dict) -> str:
    metrics, ci = report["metrics"], report.get("ci95", {})
    lines = ["| | Metric | Value | 95% CI |", "|---|---|---|---|"]
    for group, label, key, fmt in TEST_ROWS:
        interval = f"{ci[key][0]:.3f} – {ci[key][1]:.3f}" if key in ci else ""
        lines.append(f"| {group} | {label} | {fmt.format(metrics[key])} | {interval} |")
    lines.append("")
    lines.append(
        f"{report['images']} test images ({report['defective_images']} with defects). Outlines at probability "
        f"{report['threshold']:.2f}; a region counts as a defect if its peak probability reaches {report['min_peak']} "
        f"(chosen on validation). {report['mm_per_px']} mm per pixel; model from epoch {report['checkpoint_epoch']}."
    )
    return "\n".join(lines)


def edge_table(rows: list[dict]) -> str:
    lines = [
        "| Runtime | Device | Precision | Latency p50 (ms) | Images/s | Dice | AP | Defect F1 | Length error (mm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r.get('runtime', '')} | {r['device']} | {r['precision']} | failed: {r['error'][:60]} | | | | | |")
            continue
        fps = r.get("images_per_s", 1000 / r["p50_ms"] if r.get("p50_ms") else float("nan"))
        lines.append(
            f"| {r.get('runtime', '')} | {r['device']} | {r['precision']} | {r.get('p50_ms', float('nan')):.1f} | {fps:.1f} "
            f"| {r['dice']:.3f} | {r['image_ap']:.3f} | {r['defect_f1']:.3f} | {r['median_abs_length_error_mm']:.2f} |"
        )
    return "\n".join(lines)


def layers(counts: dict[str, int]) -> str:
    """{"NPU": 60} -> "NPU, all 60"; {"GPU": 58, "CPU": 2} -> "GPU 58, CPU 2"."""
    if len(counts) == 1:
        unit, n = next(iter(counts.items()))
        return f"{unit}, all {n}"
    return ", ".join(f"{unit} {n}" for unit, n in sorted(counts.items(), key=lambda item: -item[1]))


def qualcomm_table(rows: list[dict]) -> str:
    """Rows from sdi.qualcomm: latency on the device, and how closely its masks match the local FP32 model."""
    lines = [
        "| Device | Precision | Layers ran on | Latency p50 (ms) | Images/s | Masks vs local FP32 (Dice) | Defects P / R |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['device']} | {r['precision']} | failed: {r['error'][:60]} | | | | |")
        elif "p50_ms" not in r:  # the local reference: the same images on this machine
            lines.append(f"| {r['device']} | {r['precision']} | | | | 1.000 | {r['defect_precision']:.2f} / {r['defect_recall']:.2f} |")
        else:
            lines.append(
                f"| {r['device']} | {r['precision']} | {layers(r['compute_units'])} | {r['p50_ms']:.1f} | {r['images_per_s']:.0f} "
                f"| {r['agreement_with_fp32']:.3f} | {r['defect_precision']:.2f} / {r['defect_recall']:.2f} |"
            )
    return "\n".join(lines)


def main(argv=None) -> None:
    run = Path((argv or sys.argv[1:])[0])
    test = run / "test_metrics.json"
    if test.exists():
        print(test_table(json.loads(test.read_text())), end="\n\n")
    for path in sorted((run / "edge").glob("*.json")):
        rows = json.loads(path.read_text())
        print(f"<!-- {path.name} -->")
        print(qualcomm_table(rows) if path.name == "qualcomm.json" else edge_table(rows), end="\n\n")


if __name__ == "__main__":
    main()
