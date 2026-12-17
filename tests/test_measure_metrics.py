import numpy as np
import pytest

from sdi.measure import measure_defects, mm_per_px_from_reference, severity_grade
from sdi.metrics import compare_defects, dice, iou


def rectangle(shape, top, left, height, width):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[top : top + height, left : left + width] = 255
    return mask


def test_measures_a_rectangle_in_millimetres():
    mask = rectangle((100, 100), top=10, left=20, height=5, width=30)
    [defect] = measure_defects(mask, mm_per_px=0.1)
    assert defect.area_px == 150
    assert defect.area_mm2 == pytest.approx(1.5)
    assert defect.length_mm == pytest.approx(3.0) and defect.width_mm == pytest.approx(0.5)
    assert defect.x_mm == pytest.approx(3.5) and defect.y_mm == pytest.approx(1.25)


def test_diagonal_defect_length_follows_its_orientation():
    mask = np.zeros((60, 60), dtype=np.uint8)
    for i in range(40):
        mask[10 + i, 10 + i : 12 + i] = 255  # a 2-pixel-wide diagonal scratch
    [defect] = measure_defects(mask, mm_per_px=1.0)
    assert defect.length_mm == pytest.approx(40 * np.sqrt(2), rel=0.05)
    assert defect.width_mm < 3


def test_small_regions_are_noise_and_defects_are_sorted_by_size():
    mask = rectangle((50, 50), 0, 0, 10, 10) | rectangle((50, 50), 30, 30, 4, 4) | rectangle((50, 50), 45, 0, 1, 2)
    defects = measure_defects(mask, mm_per_px=1.0, min_area_px=10)
    assert [d.area_px for d in defects] == [100, 16]


def test_calibration_and_grade():
    assert mm_per_px_from_reference(500, 100) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        mm_per_px_from_reference(0, 100)
    assert [severity_grade(a, (1.0, 5.0)) for a in (0, 0.5, 1.0, 4.9, 5.0, 50)] == [0, 1, 2, 2, 3, 3]


def test_iou_and_dice():
    a = rectangle((10, 10), 0, 0, 2, 5)  # 10 pixels
    b = rectangle((10, 10), 0, 0, 2, 3)  # 6 pixels, inside a
    assert iou(a, b) == pytest.approx(0.6) and dice(a, b) == pytest.approx(0.75)
    empty = np.zeros((10, 10))
    assert iou(empty, empty) == 1.0 and dice(empty, empty) == 1.0
    assert iou(a, empty) == 0.0


def test_compare_defects_matches_misses_and_extras():
    gt = rectangle((100, 100), 10, 10, 10, 20) | rectangle((100, 100), 60, 60, 10, 10)
    pred = rectangle((100, 100), 12, 10, 10, 20) | rectangle((100, 100), 80, 10, 5, 5)
    result = compare_defects(pred, gt, mm_per_px=0.5)
    assert len(result.matches) == 1 and len(result.missed) == 1 and len(result.extra) == 1
    match = result.matches[0]
    assert match.iou == pytest.approx(160 / 240)
    assert match.pred.y_mm - match.gt.y_mm == pytest.approx(1.0)  # shifted down by 2 px of 0.5 mm
    assert result.missed[0].area_px == 100 and result.extra[0].area_px == 25


def test_one_prediction_cannot_match_two_labels():
    gt = rectangle((50, 50), 10, 10, 10, 10) | rectangle((50, 50), 10, 25, 10, 10)
    pred = rectangle((50, 50), 10, 10, 10, 25)  # one blob over both
    result = compare_defects(pred, gt, mm_per_px=1.0)
    assert len(result.matches) == 1 and len(result.missed) == 1 and not result.extra


def test_predicted_mask_drops_faint_regions_but_keeps_confident_outlines():
    from sdi.measure import predicted_mask

    prob = np.zeros((30, 30))
    prob[2:12, 2:12] = 0.6
    prob[5, 5] = 0.99  # one confident pixel: the whole region is a defect
    prob[20:25, 20:25] = 0.7  # faint everywhere: dropped
    mask = predicted_mask(prob, threshold=0.5, min_peak=0.95)
    assert mask[2:12, 2:12].all() and mask.sum() == 100
    assert np.array_equal(predicted_mask(prob, 0.5), (prob >= 0.5).astype(np.uint8))
