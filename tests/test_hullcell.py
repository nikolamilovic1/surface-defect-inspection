import math

import pytest

from sdi.hullcell import current_density, zone_range


def test_metric_form_matches_the_imperial_formula():
    # i [A/ft²] = I (27.7 - 48.7 log10 L[in]); 1 A/ft² = 0.10764 A/dm², 1 in = 25.4 mm
    for distance_mm in (10, 25.4, 50, 80):
        imperial = 2.0 * (27.7 - 48.7 * math.log10(distance_mm / 25.4)) * 0.10764
        assert current_density(distance_mm, 2.0) == pytest.approx(imperial, rel=0.01)


def test_density_falls_along_the_panel_and_zone_ranges_are_ordered():
    assert current_density(20, 2.0) == pytest.approx(7.05, abs=0.05)
    assert current_density(80, 2.0) == pytest.approx(0.74, abs=0.05)
    low, high = zone_range(20, 60, 2.0)
    assert low < high and high == pytest.approx(current_density(20, 2.0))


def test_positions_outside_the_ruler_are_rejected():
    with pytest.raises(ValueError):
        current_density(3, 2.0)
    with pytest.raises(ValueError):
        current_density(95, 2.0)
