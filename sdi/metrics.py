"""Compare predictions with expert labels: pixel overlap, matched defects and their measurements."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sdi.measure import Defect, label_defects, measure_region


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over union of two binary masks; 1.0 when both are empty."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, gt).sum() / union)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient (F1 over pixels) of two binary masks; 1.0 when both are empty."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    total = pred.sum() + gt.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(pred, gt).sum() / total)


@dataclass
class Match:
    gt: Defect
    pred: Defect
    iou: float


@dataclass
class DefectComparison:
    """Defect-level comparison of one image: matched pairs and the misses on either side."""

    matches: list[Match] = field(default_factory=list)
    missed: list[Defect] = field(default_factory=list)  # in the labels, not found by the model
    extra: list[Defect] = field(default_factory=list)  # found by the model, not in the labels


def compare_defects(
    pred_mask: np.ndarray, gt_mask: np.ndarray, mm_per_px: float, min_iou: float = 0.1, min_area_px: int = 10
) -> DefectComparison:
    """Match predicted to labelled defects, greedily by overlap; pairs need an IoU of at least `min_iou`.

    The threshold is low on purpose: a defect the model finds with a rough outline still counts as
    found, and the measurement errors then show how rough the outline is.
    """
    pred_labels, pred_ids = label_defects(pred_mask, min_area_px)
    gt_labels, gt_ids = label_defects(gt_mask, min_area_px)
    candidates = []
    for g in gt_ids:
        g_region = gt_labels == g
        for p in np.unique(pred_labels[g_region]):
            if p in pred_ids:
                overlap = iou(pred_labels == p, g_region)
                if overlap >= min_iou:
                    candidates.append((overlap, g, int(p)))
    result = DefectComparison()
    used_gt, used_pred = set(), set()
    for overlap, g, p in sorted(candidates, reverse=True):
        if g in used_gt or p in used_pred:
            continue
        used_gt.add(g)
        used_pred.add(p)
        result.matches.append(
            Match(measure_region(gt_labels == g, mm_per_px), measure_region(pred_labels == p, mm_per_px), overlap)
        )
    result.missed = [measure_region(gt_labels == g, mm_per_px) for g in gt_ids if g not in used_gt]
    result.extra = [measure_region(pred_labels == p, mm_per_px) for p in pred_ids if p not in used_pred]
    return result
