"""Tests for segmentation losses and evaluation metrics."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.metrics import (
    SegmentationMetricsAccumulator,
    compute_binary_segmentation_metrics,
)
from src.training.losses import BCEDiceLoss, DiceLoss


def test_loss_computation_decreases_for_aligned_logits() -> None:
    target = torch.zeros((2, 1, 32, 32), dtype=torch.float32)
    target[:, :, 8:24, 8:24] = 1.0

    good_logits = torch.where(target > 0.5, torch.tensor(5.0), torch.tensor(-5.0))
    bad_logits = torch.where(target > 0.5, torch.tensor(-5.0), torch.tensor(5.0))

    dice_loss = DiceLoss()
    bce_dice = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)

    assert dice_loss(good_logits, target) < 0.05
    assert dice_loss(bad_logits, target) > 0.90
    assert bce_dice(good_logits, target) < bce_dice(bad_logits, target)


def test_metrics_perfect_and_empty_mask_convention() -> None:
    gt = np.zeros((2, 32, 32), dtype=np.float32)
    gt[0, 10:20, 10:20] = 1.0  # slice 0 has tumor, slice 1 is empty

    # Perfect prediction
    probs = gt.copy()
    m = compute_binary_segmentation_metrics(probs, gt, threshold=0.5, empty_mask_convention="both_empty_is_one")
    assert np.isclose(m["dice"], 1.0)
    assert np.isclose(m["iou"], 1.0)
    assert np.isclose(m["precision"], 1.0)
    assert np.isclose(m["recall"], 1.0)
    assert np.isclose(m["specificity"], 1.0)
    assert np.isclose(m["mean_slice_dice"], 1.0)

    # Empty GT with false positive on slice 1 should yield slice_dice=0 for slice 1
    acc = SegmentationMetricsAccumulator(threshold=0.5, empty_mask_convention="both_empty_is_one")
    fp_pred = np.zeros_like(gt)
    fp_pred[0, 10:20, 10:20] = 1.0
    fp_pred[1, 0:5, 0:5] = 1.0
    acc.update(fp_pred, gt)
    res = acc.compute()
    assert np.isclose(res["mean_slice_dice"], 0.5)
    assert np.isclose(res["tumor_positive_dice"], 1.0)
