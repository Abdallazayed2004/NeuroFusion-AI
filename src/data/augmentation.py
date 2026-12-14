"""Medical-image data augmentation pipeline (applied strictly to training slices only)."""

from __future__ import annotations

from typing import Callable, Tuple

import albumentations as A
import cv2
import numpy as np


def build_train_augmentations(image_size: int = 256) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Create reproducible Albumentations transform for 2D brain MRI segmentation.

    Uses spatial transforms that preserve anatomical plausibility (horizontal flip,
    small rotation, mild scale/shift, mild elastic deformation) with nearest-neighbor
    interpolation for binary masks, plus mild intensity jitter.
    """
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.05, 0.05),
                rotate=(-12, 12),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.7,
            ),
            A.ElasticTransform(
                alpha=18.0,
                sigma=4.0,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.25,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.12,
                contrast_limit=0.12,
                p=0.5,
            ),
            A.Resize(
                height=image_size,
                width=image_size,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
            ),
        ]
    )

    def _apply(image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        res = transform(image=image.astype(np.float32), mask=mask.astype(np.float32))
        aug_img = np.clip(res["image"], 0.0, 1.0).astype(np.float32)
        aug_mask = (res["mask"] > 0.5).astype(np.float32)
        return aug_img, aug_mask

    return _apply
