import math

import numpy as np

from sdi.report import choose_min_peak, grade_kappa


def test_region_confidence_drops_false_alarms_without_losing_defects():
    defect = np.zeros((40, 40), dtype=np.uint8)
    defect[5:15, 5:15] = 1
    prob = np.zeros((40, 40))
    prob[5:15, 5:15] = 0.99  # a real defect, found with confidence 0.99
    faint = np.zeros((40, 40))
    faint[20:30, 20:30] = 0.9  # a less confident false alarm on a good part
    results = [(prob, defect), (faint, np.zeros((40, 40), dtype=np.uint8))]
    min_peak, table = choose_min_peak(results, mm_per_px=0.1, min_area_px=10, grade_bounds=(1.0, 2.0))
    # Strictest value that keeps the real defect: drops the 0.9 blob, keeps the 0.99 defect.
    assert min_peak == 0.99
    assert table[min_peak]["defect_f1"] == 1.0 and table[0.5]["defect_precision"] == 0.5
    assert table[0.995]["defect_recall"] == 0.0  # stricter would miss it
    assert table[min_peak]["dice"] == 1.0  # the kept outline is unchanged


def test_grade_kappa_is_nan_only_when_undefined():
    assert math.isnan(grade_kappa([0, 0], [0, 0]))
    assert grade_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
