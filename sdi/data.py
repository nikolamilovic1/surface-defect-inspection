"""KolektorSDD2: file index, splits, and a PyTorch dataset with padding that keeps the pixel scale.

The archive holds `train/` and `test/`; every image `<id>.png` has a mask `<id>_GT.png` drawn by
the manufacturer's inspectors (empty for defect-free images). The official test split stays the
test set; the official train split is divided into training and validation images.

Images are padded, never resized, to a size the network accepts. Resizing would change the
millimetres per pixel and so every measurement; padding only adds a border that is cut off again
before measuring.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# KolektorSDD2 images vary from about 229 x 630 to 241 x 665 pixels (601 distinct sizes). The input
# is the next multiple of 32 above the largest, so the U-Net accepts it and no image is cropped.
INPUT_HEIGHT = 672
INPUT_WIDTH = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Sample:
    id: str
    image: Path
    mask: Path
    defective: bool


def index_split(folder: str | Path) -> list[Sample]:
    """All image/mask pairs in one split folder, sorted by id.

    The official archive also holds `train/10301 (copy).png` and its mask, byte-identical copies of
    image 10301; files with " (copy)" in the name are skipped, which gives the published 2,331
    training images.
    """
    folder = Path(folder)
    samples = []
    for image in sorted(folder.glob("*.png")):
        if image.stem.endswith("_GT") or " (copy)" in image.name:
            continue
        mask = image.with_name(f"{image.stem}_GT.png")
        if not mask.exists():
            raise FileNotFoundError(f"No mask for {image}")
        defective = bool(cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE).any())
        samples.append(Sample(image.stem, image, mask, defective))
    return samples


def train_val_split(samples: list[Sample], val_fraction: float = 0.15, seed: int = 0) -> tuple[list[Sample], list[Sample]]:
    """Stratified split: defective and defect-free images keep their proportion in both parts."""
    rng = random.Random(seed)
    train, val = [], []
    for group in ([s for s in samples if s.defective], [s for s in samples if not s.defective]):
        group = group[:]
        rng.shuffle(group)
        n_val = round(len(group) * val_fraction)
        val += group[:n_val]
        train += group[n_val:]
    return sorted(train, key=lambda s: s.id), sorted(val, key=lambda s: s.id)


def file_hash(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def duplicates_across(a: list[Sample], b: list[Sample]) -> list[tuple[str, str]]:
    """Byte-identical images present in both lists: they would leak test images into training."""
    hashes = {file_hash(s.image): s.id for s in a}
    return [(hashes[h], s.id) for s in b if (h := file_hash(s.image)) in hashes]


def load_pair(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    """RGB image (uint8, H x W x 3) and binary mask (uint8 0/1, H x W)."""
    image = cv2.cvtColor(cv2.imread(str(sample.image), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = (cv2.imread(str(sample.mask), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    if image.shape[:2] != mask.shape:
        raise ValueError(f"{sample.id}: image {image.shape[:2]} and mask {mask.shape} differ")
    return image, mask


def pad(array: np.ndarray, height: int = INPUT_HEIGHT, width: int = INPUT_WIDTH) -> np.ndarray:
    """Pad at the bottom and right with zeros (crop if larger, which no KolektorSDD2 image is)."""
    array = array[:height, :width]
    out = np.zeros((height, width, *array.shape[2:]), dtype=array.dtype)
    out[: array.shape[0], : array.shape[1]] = array
    return out


def normalize(image: np.ndarray) -> np.ndarray:
    """uint8 RGB (H x W x 3) -> float32 CHW with ImageNet statistics, as the pretrained encoder expects."""
    return ((image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


class DefectDataset:
    """A map-style dataset of (image tensor, mask tensor, original height, original width)."""

    def __init__(self, samples: list[Sample], augment=None):
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        import torch

        image, mask = load_pair(self.samples[i])
        height, width = mask.shape
        if self.augment is not None:
            out = self.augment(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        x = torch.from_numpy(normalize(pad(image)))
        y = torch.from_numpy(pad(mask)[None].astype(np.float32))
        return x, y, height, width


def train_augmentation():
    """Flips and mild photometric changes. No rotation or scaling: they would change the geometry the
    measurements rely on, and the camera in an inspection station is fixed."""
    import albumentations as A

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.GaussNoise(std_range=(0.01, 0.04), p=0.2),
        ]
    )
