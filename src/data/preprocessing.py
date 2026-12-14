"""Reproducible MRI slice preprocessing and tensor conversion."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch


def normalize_mri_slice(image: np.ndarray) -> np.ndarray:
    """Normalize an MRI image (H, W, C) per-channel over non-zero brain foreground or full slice.

    Uses per-channel z-score standardization (mean=0, std=1) clipped to [-5, 5] and
    rescaled to [0, 1] float32, which preserves relative intensity contrast across
    MRI sequences while remaining invariant to scanner gain shifts.
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        ch = arr[..., c]
        nonzero = ch > 0
        if np.any(nonzero):
            mean = float(ch[nonzero].mean())
            std = float(ch[nonzero].std())
        else:
            mean = float(ch.mean())
            std = float(ch.std())
        if std < 1e-6:
            # Constant or near-zero channel
            max_val = float(ch.max())
            out[..., c] = ch / max_val if max_val > 1e-6 else 0.0
        else:
            z = (ch - mean) / std
            z = np.clip(z, -5.0, 5.0)
            out[..., c] = (z + 5.0) / 10.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def preprocess_pair(
    image: np.ndarray,
    mask: np.ndarray,
    image_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize image (bilinear) and mask (nearest-neighbor), normalize MRI, binarize mask."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]

    if img.shape[0] != image_size or img.shape[1] != image_size:
        img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)

    msk = np.asarray(mask)
    if msk.ndim == 3:
        msk = msk[..., 0]
    if msk.shape[0] != image_size or msk.shape[1] != image_size:
        msk = cv2.resize(msk, (image_size, image_size), interpolation=cv2.INTER_NEAREST)

    img_norm = normalize_mri_slice(img)
    msk_bin = (msk > 0).astype(np.float32)
    return img_norm, msk_bin


def preprocess_image_array(
    image: np.ndarray,
    image_size: int = 256,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Preprocess an inference MRI image to (C, H, W) tensor and uint8 visualization array."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]

    if img.shape[0] != image_size or img.shape[1] != image_size:
        img_resized = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img

    img_norm = normalize_mri_slice(img_resized)
    tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1)).copy()).float()
    vis = (np.clip(img_norm, 0.0, 1.0) * 255.0).astype(np.uint8)
    return tensor, vis
