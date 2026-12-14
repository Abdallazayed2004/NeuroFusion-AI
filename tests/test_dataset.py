"""Tests for dataset discovery, preprocessing, and DataLoader batching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import load_config
from src.data import (
    LGGSegmentationDataset,
    discover_dataset_records,
    preprocess_pair,
    resolve_dataset_root,
)
from src.data.augmentation import build_train_augmentations


def test_preprocess_pair_shapes_and_binary_mask() -> None:
    img = np.random.randint(0, 255, size=(128, 128, 3), dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[32:64, 32:64] = 255

    img_out, mask_out = preprocess_pair(img, mask, image_size=256)
    assert img_out.shape == (256, 256, 3)
    assert img_out.dtype == np.float32
    assert float(img_out.min()) >= 0.0 and float(img_out.max()) <= 1.0
    assert mask_out.shape == (256, 256)
    assert set(np.unique(mask_out).tolist()).issubset({0.0, 1.0})


def test_train_augmentations_preserve_binary_masks() -> None:
    img = np.random.rand(256, 256, 3).astype(np.float32)
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[80:140, 80:140] = 1.0

    aug = build_train_augmentations(image_size=256)
    aug_img, aug_mask = aug(img, mask)
    assert aug_img.shape == (256, 256, 3)
    assert aug_mask.shape == (256, 256)
    assert set(np.unique(aug_mask).tolist()).issubset({0.0, 1.0})


def test_synthetic_dataset_discovery_and_loading(tmp_path: Path) -> None:
    k3m = tmp_path / "kaggle_3m"
    for p_idx in range(6):
        p_dir = k3m / f"TCGA_TEST_{1000 + p_idx}_20000101"
        p_dir.mkdir(parents=True)
        for s_idx in range(3):
            img = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
            msk = np.zeros((64, 64), dtype=np.uint8)
            if s_idx == 1:
                msk[16:40, 16:40] = 255
            Image.fromarray(img).save(p_dir / f"slice_{s_idx}.png")
            Image.fromarray(msk).save(p_dir / f"slice_{s_idx}_mask.png")

    root = resolve_dataset_root(tmp_path)
    assert root == k3m
    records, report = discover_dataset_records(tmp_path, validate_files=True)
    assert len(records) == 18
    assert report["corrupted_count"] == 0
    assert report["unmatched_images_count"] == 0

    ds = LGGSegmentationDataset(records[:4], image_size=256)
    sample = ds[0]
    assert sample["image"].shape == (3, 256, 256)
    assert sample["mask"].shape == (1, 256, 256)


def test_real_lgg_dataset_if_present() -> None:
    cfg = load_config()
    raw_dir = cfg.resolve_path(cfg.data.raw_dir)
    if not raw_dir.exists():
        pytest.skip("Real LGG dataset not present in local workspace.")
    records, report = discover_dataset_records(raw_dir, validate_files=False)
    assert len(records) == 3929
    assert report["total_patient_dirs"] == 110
    assert report["unmatched_images_count"] == 0
    assert report["unmatched_masks_count"] == 0
