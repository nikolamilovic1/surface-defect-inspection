"""Test-set metrics from probability maps and label masks, without PyTorch.

Shared by `sdi.evaluate` (PyTorch model) and `sdi.edge` (ONNX Runtime and OpenVINO, which run in
containers without PyTorch), so every runtime is scored the same way.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from sdi.measure import measure_defects, predicted_mask, severity_grade
from sdi.metrics import compare_defects

# KolektorSDD2 does not publish its pixel size; 0.1 mm per pixel makes an image about 23 x 63 mm.
# Measurements scale linearly with this factor, so the errors in pixels are 10x the numbers in mm.
DEFAULT_MM_PER_PX = 0.1


MIN_PEAK_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999)


def by_min_peak(results, mm_per_px: float, min_area_px: int, grade_bounds, threshold: float = 0.5) -> dict:
    """Defect precision, recall and F1, pixel Dice and length error at every region confidence in the grid."""
    table = {}
    for min_peak in MIN_PEAK_GRID:
        m = summarize(per_image_records(results, mm_per_px, threshold, min_area_px, grade_bounds, min_peak))
        table[min_peak] = {k: m[k] for k in ("dice", "defect_precision", "defect_recall", "defect_f1", "median_abs_length_error_mm")}
    return table


def choose_min_peak(results, mm_per_px: float, min_area_px: int, grade_bounds, threshold: float = 0.5) -> tuple[float, dict]:
    """The region confidence (`min_peak`) to use, chosen on `results` (validation images, never test):
    the strictest one that still finds every defect found without it, i.e. it removes false alarms
    but costs no recall, because in inspection a missed defect costs more than a false alarm.
    Returns it with the validation table from `by_min_peak`.

    The outline threshold stays at `threshold`: the predictions are so sharp that pixel Dice on
    validation barely moves between 0.1 and 0.9, while a higher outline threshold would shrink the
    outlines and the measurements with them.
    """
    table = by_min_peak(results, mm_per_px, min_area_px, grade_bounds, threshold)
    full_recall = table[MIN_PEAK_GRID[0]]["defect_recall"]
    keeps_recall = [v for v in MIN_PEAK_GRID if table[v]["defect_recall"] >= full_recall]
    return max(keeps_recall), table


def grade_thresholds(train_masks: list[np.ndarray], mm_per_px: float) -> tuple[float, float]:
    """Grade boundaries at the terciles of the labelled defect area of defective training images."""
    areas = [m.sum() * mm_per_px**2 for m in train_masks if m.any()]
    return tuple(float(q) for q in np.quantile(areas, [1 / 3, 2 / 3]))


def per_image_records(results, mm_per_px: float, threshold: float, min_area_px: int, thresholds, min_peak: float = 0.0) -> list[dict]:
    records = []
    for prob, mask in results:
        pred = predicted_mask(prob, threshold, min_peak)
        comparison = compare_defects(pred, mask, mm_per_px, min_area_px=min_area_px)
        pred_area = sum(d.area_mm2 for d in measure_defects(pred, mm_per_px, min_area_px))
        gt_area = sum(d.area_mm2 for d in measure_defects(mask, mm_per_px, min_area_px))
        records.append(
            {
                "inter": int(np.logical_and(pred > 0, mask > 0).sum()),
                "pred_px": int(pred.sum()),
                "gt_px": int(mask.sum()),
                "score": float(prob.max()),
                "defective": bool(mask.any()),
                "tp": len(comparison.matches),
                "fn": len(comparison.missed),
                "fp": len(comparison.extra),
                "errors": [
                    {
                        "area_mm2": m.pred.area_mm2 - m.gt.area_mm2,
                        "area_rel": (m.pred.area_mm2 - m.gt.area_mm2) / m.gt.area_mm2,
                        "length_mm": m.pred.length_mm - m.gt.length_mm,
                        "position_mm": float(np.hypot(m.pred.x_mm - m.gt.x_mm, m.pred.y_mm - m.gt.y_mm)),
                    }
                    for m in comparison.matches
                ],
                "grade_pred": severity_grade(pred_area, thresholds),
                "grade_gt": severity_grade(gt_area, thresholds),
            }
        )
    return records


def summarize(records: list[dict]) -> dict[str, float]:
    inter = sum(r["inter"] for r in records)
    pred_px = sum(r["pred_px"] for r in records)
    gt_px = sum(r["gt_px"] for r in records)
    tp, fn, fp = (sum(r[k] for r in records) for k in ("tp", "fn", "fp"))
    labels = [int(r["defective"]) for r in records]
    scores = [r["score"] for r in records]
    per_image_dice = [2 * r["inter"] / (r["pred_px"] + r["gt_px"]) for r in records if r["defective"]]
    errors = [e for r in records for e in r["errors"]]
    both = 0 < sum(labels) < len(labels)
    return {
        "dice": 2 * inter / (pred_px + gt_px) if pred_px + gt_px else 1.0,
        "iou": inter / (pred_px + gt_px - inter) if pred_px + gt_px - inter else 1.0,
        "dice_per_defective_image": float(np.mean(per_image_dice)) if per_image_dice else float("nan"),
        "image_auroc": float(roc_auc_score(labels, scores)) if both else float("nan"),
        "image_ap": float(average_precision_score(labels, scores)) if both else float("nan"),
        "defect_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "defect_recall": tp / (tp + fn) if tp + fn else float("nan"),
        "defect_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
        "median_abs_area_error_mm2": float(np.median([abs(e["area_mm2"]) for e in errors])) if errors else float("nan"),
        "median_abs_area_error_rel": float(np.median([abs(e["area_rel"]) for e in errors])) if errors else float("nan"),
        "median_abs_length_error_mm": float(np.median([abs(e["length_mm"]) for e in errors])) if errors else float("nan"),
        "median_position_error_mm": float(np.median([e["position_mm"] for e in errors])) if errors else float("nan"),
        "grade_kappa": grade_kappa([r["grade_gt"] for r in records], [r["grade_pred"] for r in records]),
    }


def grade_kappa(gt: list[int], pred: list[int]) -> float:
    """Quadratic-weighted Cohen's kappa: agreement on an ordinal grade beyond chance; NaN when undefined
    (both sides give a single grade, which only happens in tiny resamples)."""
    if len(set(gt) | set(pred)) < 2:
        return float("nan")
    return float(cohen_kappa_score(gt, pred, labels=[0, 1, 2, 3], weights="quadratic"))


def bootstrap(records: list[dict], keys: list[str], n: int = 1000, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% percentile intervals from resampling test images with replacement."""
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in keys}
    for _ in range(n):
        picked = [records[i] for i in rng.integers(0, len(records), len(records))]
        summary = summarize(picked)
        for k in keys:
            samples[k].append(summary[k])
    return {k: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5])) for k, v in samples.items()}
