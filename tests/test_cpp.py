"""The C++ measurement (cpp/) gives the same numbers as sdi.measure on the same mask.

The test builds cpp/ with CMake. It is skipped where CMake, a C++ compiler or OpenCV's development
files are missing, unless REQUIRE_CPP is set: CI sets it, so there it fails instead of skipping.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from sdi.measure import measure_defects

CPP = Path(__file__).resolve().parents[1] / "cpp"


def unavailable(reason: str) -> None:
    if os.environ.get("REQUIRE_CPP"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def measure_defects_cpp(tmp_path_factory) -> Path:
    if not shutil.which("cmake"):
        unavailable("CMake is not installed")
    build = tmp_path_factory.mktemp("cpp-build")
    configure = subprocess.run(["cmake", "-S", str(CPP), "-B", str(build)], capture_output=True, text=True)
    if configure.returncode:
        unavailable(f"cannot configure cpp/ (is OpenCV's development package installed?)\n{configure.stderr[-2000:]}")
    compiled = subprocess.run(["cmake", "--build", str(build)], capture_output=True, text=True)
    assert compiled.returncode == 0, compiled.stdout[-2000:] + compiled.stderr[-2000:]
    return build / "measure_defects"


def mask_with_defects() -> np.ndarray:
    """Shapes to get right: a straight bar, a bar at 30 degrees, an ellipse, an L, and a speck below 10 px."""
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[20:30, 15:55] = 255
    bar = cv2.boxPoints(((200.0, 60.0), (70.0, 12.0), 30.0))
    cv2.fillPoly(mask, [np.round(bar).astype(np.int32)], 255)
    cv2.ellipse(mask, (90, 160), (35, 14), 120, 0, 360, 255, -1)
    mask[150:200, 220:232] = 255
    mask[188:200, 232:270] = 255
    mask[5:8, 300:303] = 255  # 9 pixels: noise, not a defect
    return mask


def test_cpp_measures_the_same_as_python(measure_defects_cpp, tmp_path):
    mask = mask_with_defects()
    path = tmp_path / "mask.png"
    cv2.imwrite(str(path), mask)
    run = subprocess.run([str(measure_defects_cpp), str(path), "0.1"], capture_output=True, text=True, check=True)
    cpp = list(csv.DictReader(run.stdout.splitlines()))
    python = measure_defects(mask, 0.1)
    assert len(python) == 4 and len(cpp) == len(python)
    for row, defect in zip(cpp, python):
        assert int(row["area_px"]) == defect.area_px
        for key in ("area_mm2", "length_mm", "width_mm", "x_mm", "y_mm"):
            assert float(row[key]) == pytest.approx(getattr(defect, key), abs=1e-3), key
