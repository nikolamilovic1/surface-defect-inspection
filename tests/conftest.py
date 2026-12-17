from pathlib import Path

import cv2
import numpy as np
import pytest


def write_pair(folder: Path, sample_id: str, defect: tuple[int, int, int, int] | None, size=(630, 230), seed=0):
    """A synthetic KolektorSDD2-style pair: <id>.png and <id>_GT.png, optionally with a bright defect."""
    rng = np.random.default_rng(seed)
    height, width = size
    image = rng.integers(90, 110, (height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    if defect:
        top, left, h, w = defect
        image[top : top + h, left : left + w] = 230
        mask[top : top + h, left : left + w] = 255
    cv2.imwrite(str(folder / f"{sample_id}.png"), image)
    cv2.imwrite(str(folder / f"{sample_id}_GT.png"), mask)


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """train/ with 12 images (4 defective) and test/ with 4 (2 defective)."""
    root = tmp_path / "KolektorSDD2"
    for split, n, n_defective in (("train", 12, 4), ("test", 4, 2)):
        folder = root / split
        folder.mkdir(parents=True)
        for i in range(n):
            defect = (100 + 20 * i, 50, 30, 40) if i < n_defective else None
            write_pair(folder, f"{split[:2]}{i:03d}", defect, seed=i + (0 if split == "train" else 100))
    return root
