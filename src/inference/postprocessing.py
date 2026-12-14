"""Postprocessing and quantitative mask statistics for segmentation inference."""

from __future__ import annotations

from typing import Dict

import numpy as np
from skimage import measure


def postprocess_probability_map(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    min_component_pixels: int = 0,
) -> np.ndarray:
    """Convert a 2D probability map [0, 1] into a binary uint8 mask {0, 1}."""
    probs = np.asarray(prob_map, dtype=np.float32)
    mask = (probs >= threshold).astype(np.uint8)

    if min_component_pixels > 0 and mask.sum() > 0:
        labeled = measure.label(mask, connectivity=2)
        cleaned = np.zeros_like(mask)
        for region in measure.regionprops(labeled):
            if region.area >= min_component_pixels:
                cleaned[labeled == region.label] = 1
        mask = cleaned

    return mask


def compute_mask_statistics(prob_map: np.ndarray, binary_mask: np.ndarray) -> Dict[str, float | int]:
    """Compute non-fabricated segmentation statistics from model probabilities and mask."""
    probs = np.asarray(prob_map, dtype=np.float32)
    mask = (np.asarray(binary_mask) > 0)
    total_pixels = int(mask.size)
    tumor_pixels = int(mask.sum())
    tumor_coverage_pct = (tumor_pixels / max(1, total_pixels)) * 100.0

    mean_conf_fg = float(probs[mask].mean()) if tumor_pixels > 0 else 0.0
    max_prob = float(probs.max())
    mean_prob_all = float(probs.mean())
    # Confidence margin: average |p - 0.5| * 2 across pixels -> [0, 1]
    confidence_index = float(np.mean(np.abs(probs - 0.5) * 2.0))

    labeled = measure.label(mask.astype(np.uint8), connectivity=2)
    num_components = int(labeled.max())

    return {
        "tumor_pixels": tumor_pixels,
        "total_pixels": total_pixels,
        "tumor_coverage_pct": round(tumor_coverage_pct, 3),
        "num_connected_regions": num_components,
        "mean_foreground_probability": round(mean_conf_fg, 4),
        "max_tumor_probability": round(max_prob, 4),
        "mean_global_probability": round(mean_prob_all, 4),
        "model_confidence_index": round(confidence_index, 4),
    }
