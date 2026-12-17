"""Hull cell panels: convert a position on the panel to the current density that plated it.

In the standard 267 mL Hull cell the cathode panel stands at an angle to the anode, so the current
density falls along the panel. An expert reads it off a Hull cell ruler; the empirical relation is

    i [A/ft²] = I * (27.7 - 48.7 * log10(L [in]))   =>   i [A/dm²] = I * (5.10 - 5.24 * log10(L [cm]))

with I the cell current in amperes and L the distance from the high-current-density end. A model
that segments the zones of a plated panel (burnt, bright, matte, ...) and measures their edges in
millimetres can turn them into the current-density range an expert would report.
"""

from __future__ import annotations

import math

# The relation holds on the usable part of the 100 mm panel, away from both ends.
VALID_CM = (0.635, 8.255)


def current_density(distance_mm: float, cell_current_a: float) -> float:
    """Current density (A/dm²) at `distance_mm` from the high-current-density end of a 267 mL Hull cell panel."""
    distance_cm = distance_mm / 10
    low, high = VALID_CM
    if not low <= distance_cm <= high:
        raise ValueError(f"{distance_mm} mm is outside the ruler's range of {low * 10:.1f}-{high * 10:.1f} mm")
    return cell_current_a * (5.10 - 5.24 * math.log10(distance_cm))


def zone_range(start_mm: float, end_mm: float, cell_current_a: float) -> tuple[float, float]:
    """Current-density range (low, high) in A/dm² of a zone between two positions on the panel."""
    a, b = current_density(start_mm, cell_current_a), current_density(end_mm, cell_current_a)
    return (min(a, b), max(a, b))
