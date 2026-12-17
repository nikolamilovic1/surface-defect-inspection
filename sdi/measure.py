"""Measure defects in a binary mask: area, length, width and position in millimetres.

Each connected region of the mask (8-connectivity) is one defect. Sizes come from the pixel
count and the minimum-area rectangle around the region, converted with a calibration factor
(millimetres per pixel), so the same code serves predicted and expert masks.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Defect:
    area_mm2: float
    length_mm: float  # longer side of the minimum-area rectangle
    width_mm: float  # shorter side
    x_mm: float  # centroid, from the left edge of the image
    y_mm: float  # centroid, from the top edge
    area_px: int


def mm_per_px_from_reference(length_px: float, length_mm: float) -> float:
    """Calibration from an object of known size in the image, e.g. a test panel's 100 mm edge."""
    if length_px <= 0 or length_mm <= 0:
        raise ValueError("Both lengths must be positive.")
    return length_mm / length_px


def predicted_mask(prob: np.ndarray, threshold: float = 0.5, min_peak: float = 0.0) -> np.ndarray:
    """Binary mask from a probability map: the pixels at or above `threshold`, keeping only the regions
    whose highest probability reaches `min_peak`.

    Two questions, two thresholds: `min_peak` decides whether a region is a defect at all (faint blobs
    are dropped), `threshold` draws the outline of the regions that are kept, so suppressing false
    alarms does not shrink the outlines that are measured.
    """
    mask = (np.asarray(prob) >= threshold).astype(np.uint8)
    if min_peak <= threshold:
        return mask
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    peaks = np.zeros(count)
    np.maximum.at(peaks, labels.ravel(), np.asarray(prob, dtype=np.float64).ravel())
    keep = peaks >= min_peak
    keep[0] = False  # background
    return keep[labels].astype(np.uint8)


def label_defects(mask: np.ndarray, min_area_px: int = 10) -> tuple[np.ndarray, list[int]]:
    """Label image of the defects and the ids of those at least `min_area_px` large (smaller ones are noise)."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area_px]
    return labels, keep


def measure_region(region: np.ndarray, mm_per_px: float) -> Defect:
    """Measure one defect given as a boolean mask of its pixels."""
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        raise ValueError("The region is empty.")
    points = np.stack([xs, ys], axis=1).astype(np.float32)
    _, (w, h), _ = cv2.minAreaRect(points)
    # minAreaRect spans pixel centres, so a row of n pixels measures n - 1; add one pixel to each side.
    length_px, width_px = max(w, h) + 1.0, min(w, h) + 1.0
    return Defect(
        area_mm2=len(xs) * mm_per_px**2,
        length_mm=length_px * mm_per_px,
        width_mm=width_px * mm_per_px,
        x_mm=(float(xs.mean()) + 0.5) * mm_per_px,
        y_mm=(float(ys.mean()) + 0.5) * mm_per_px,
        area_px=len(xs),
    )


def measure_defects(mask: np.ndarray, mm_per_px: float, min_area_px: int = 10) -> list[Defect]:
    """All defects in a mask, largest first."""
    labels, ids = label_defects(mask, min_area_px)
    defects = [measure_region(labels == i, mm_per_px) for i in ids]
    return sorted(defects, key=lambda d: -d.area_px)


def severity_grade(total_area_mm2: float, thresholds_mm2: tuple[float, ...]) -> int:
    """0 for no defect, then 1, 2, ... as the total defect area passes each threshold.

    A stand-in for an expert's rating of a panel, which is usually an ordinal scale.
    """
    if total_area_mm2 <= 0:
        return 0
    return 1 + sum(total_area_mm2 >= t for t in sorted(thresholds_mm2))
