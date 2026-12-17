import json
import shutil

import numpy as np
import pytest

from sdi.data import (
    INPUT_HEIGHT,
    INPUT_WIDTH,
    DefectDataset,
    duplicates_across,
    index_split,
    load_pair,
    normalize,
    pad,
    train_val_split,
)
from sdi.evaluate import main as evaluate
from sdi.train import balanced_sampler, main as train, validation_metrics


def test_index_finds_pairs_and_defects(tiny_dataset):
    samples = index_split(tiny_dataset / "train")
    assert len(samples) == 12 and sum(s.defective for s in samples) == 4
    image, mask = load_pair(samples[0])
    assert image.shape == (630, 230, 3) and set(np.unique(mask)) == {0, 1}


def test_stray_copies_in_the_archive_are_skipped(tiny_dataset):
    train = tiny_dataset / "train"
    shutil.copy(train / "tr000.png", train / "tr000 (copy).png")
    shutil.copy(train / "tr000_GT.png", train / "tr000_GT (copy).png")
    assert len(index_split(train)) == 12


def test_a_missing_mask_is_an_error(tiny_dataset):
    (tiny_dataset / "train" / "tr000_GT.png").unlink()
    with pytest.raises(FileNotFoundError):
        index_split(tiny_dataset / "train")


def test_split_is_stratified_disjoint_and_reproducible(tiny_dataset):
    samples = index_split(tiny_dataset / "train")
    train, val = train_val_split(samples, val_fraction=0.25, seed=0)
    assert len(train) + len(val) == 12 and not {s.id for s in train} & {s.id for s in val}
    assert sum(s.defective for s in val) == 1 and len(val) == 3
    assert train_val_split(samples, val_fraction=0.25, seed=0) == (train, val)


def test_duplicates_across_splits_are_found(tiny_dataset):
    train = index_split(tiny_dataset / "train")
    shutil.copy(train[0].image, tiny_dataset / "test" / "copy.png")
    shutil.copy(train[0].mask, tiny_dataset / "test" / "copy_GT.png")
    assert duplicates_across(train, index_split(tiny_dataset / "test")) == [(train[0].id, "copy")]


def test_padding_keeps_pixels_in_place():
    mask = np.zeros((630, 230), dtype=np.uint8)
    mask[10, 20] = 1
    padded = pad(mask)
    assert padded.shape == (INPUT_HEIGHT, INPUT_WIDTH) and padded[10, 20] == 1 and padded.sum() == 1
    image = normalize(np.full((4, 4, 3), 255, dtype=np.uint8))
    assert image.shape == (3, 4, 4) and image.dtype == np.float32


def test_dataset_returns_padded_tensors_and_original_size(tiny_dataset):
    x, y, height, width = DefectDataset(index_split(tiny_dataset / "train"))[0]
    assert tuple(x.shape) == (3, INPUT_HEIGHT, INPUT_WIDTH) and tuple(y.shape) == (1, INPUT_HEIGHT, INPUT_WIDTH)
    assert (height, width) == (630, 230)


def test_balanced_sampler_draws_defective_images_often():
    defective = [True] * 10 + [False] * 90
    drawn = list(balanced_sampler(defective, 0.5, 4000, seed=0))
    share = np.mean([defective[i] for i in drawn])
    assert 0.45 < share < 0.55


def test_validation_metrics_count_false_alarms_on_clean_images():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:2, :5] = 1
    perfect = [(mask.astype(float), mask), (np.zeros((10, 10)), np.zeros((10, 10), dtype=np.uint8))]
    assert validation_metrics(perfect)["dice"] == pytest.approx(1.0)
    false_alarm = [(mask.astype(float), mask), (np.ones((10, 10)) * 0.9, np.zeros((10, 10), dtype=np.uint8))]
    assert validation_metrics(false_alarm)["dice"] == pytest.approx(20 / 120)


def test_train_and_evaluate_end_to_end(tiny_dataset, tmp_path):
    """Two epochs on synthetic data with random weights: checks the plumbing, not the accuracy."""
    out = tmp_path / "run"
    result = train(["--data", str(tiny_dataset), "--out", str(out), "--epochs", "2", "--epoch-size", "8",
                    "--batch-size", "4", "--workers", "0", "--no-pretrained"])
    assert (out / "model.pt").exists() and len(result["history"]) == 2
    report = evaluate(["--checkpoint", str(out / "model.pt"), "--data", str(tiny_dataset), "--workers", "0"])
    saved = json.loads((out / "test_metrics.json").read_text())
    assert saved["images"] == 4 and saved["defective_images"] == 2
    assert set(report["metrics"]) >= {"dice", "image_ap", "defect_f1", "grade_kappa", "median_abs_length_error_mm"}
