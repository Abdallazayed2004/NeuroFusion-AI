"""Scientific binary segmentation metrics with explicit empty-mask handling."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def _slice_dice_and_iou(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    empty_mask_convention: str = "both_empty_is_one",
) -> tuple[float, float]:
    """Compute per-slice Dice and IoU under a documented empty-mask convention.

    Conventions:
        - 'both_empty_is_one': If both GT and Pred are empty, Dice=1.0, IoU=1.0.
          If GT is empty and Pred is non-empty (false positive), Dice=0.0, IoU=0.0.
        - 'skip_both_empty': Returns (nan, nan) when both GT and Pred are empty.
    """
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())
    if gt_sum == 0 and pred_sum == 0:
        if empty_mask_convention == "both_empty_is_one":
            return 1.0, 1.0
        return float("nan"), float("nan")
    if gt_sum == 0 and pred_sum > 0:
        return 0.0, 0.0
    if gt_sum > 0 and pred_sum == 0:
        return 0.0, 0.0

    intersection = float(np.logical_and(pred_bin, gt_bin).sum())
    union = float(np.logical_or(pred_bin, gt_bin).sum())
    dice = (2.0 * intersection) / float(pred_sum + gt_sum)
    iou = intersection / union
    return dice, iou


def compute_binary_segmentation_metrics(
    probs_or_preds: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    empty_mask_convention: str = "both_empty_is_one",
) -> Dict[str, float]:
    """Compute metrics for a single 2D slice or batch (N, H, W) / (N, 1, H, W)."""
    acc = SegmentationMetricsAccumulator(
        threshold=threshold,
        empty_mask_convention=empty_mask_convention,
    )
    acc.update(probs_or_preds, targets)
    return acc.compute()


class SegmentationMetricsAccumulator:
    """Streaming accumulator for global pixel-level and per-slice segmentation metrics."""

    def __init__(
        self,
        threshold: float = 0.5,
        empty_mask_convention: str = "both_empty_is_one",
    ) -> None:
        self.threshold = float(threshold)
        self.empty_mask_convention = empty_mask_convention
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.slice_dices: List[float] = []
        self.slice_ious: List[float] = []
        self.tumor_slice_dices: List[float] = []
        self.tumor_slice_ious: List[float] = []

    def update(self, probs: np.ndarray, targets: np.ndarray) -> None:
        p = np.asarray(probs, dtype=np.float32)
        t = np.asarray(targets, dtype=np.float32)

        if p.ndim == 2:
            p = p[None, ...]
        elif p.ndim == 4 and p.shape[1] == 1:
            p = p[:, 0, ...]

        if t.ndim == 2:
            t = t[None, ...]
        elif t.ndim == 4 and t.shape[1] == 1:
            t = t[:, 0, ...]

        pred_bin = p >= self.threshold
        gt_bin = t >= 0.5

        self.tp += int(np.logical_and(pred_bin, gt_bin).sum())
        self.fp += int(np.logical_and(pred_bin, ~gt_bin).sum())
        self.fn += int(np.logical_and(~pred_bin, gt_bin).sum())
        self.tn += int(np.logical_and(~pred_bin, ~gt_bin).sum())

        for i in range(pred_bin.shape[0]):
            d, iou = _slice_dice_and_iou(
                pred_bin[i],
                gt_bin[i],
                empty_mask_convention=self.empty_mask_convention,
            )
            if not np.isnan(d):
                self.slice_dices.append(d)
                self.slice_ious.append(iou)
            if int(gt_bin[i].sum()) > 0:
                self.tumor_slice_dices.append(d if not np.isnan(d) else 0.0)
                self.tumor_slice_ious.append(iou if not np.isnan(iou) else 0.0)

    def confusion_matrix(self) -> np.ndarray:
        """Return 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
        return np.array([[self.tn, self.fp], [self.fn, self.tp]], dtype=np.int64)

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        tp, fp, fn, tn = float(self.tp), float(self.fp), float(self.fn), float(self.tn)

        global_dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        global_iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        f1 = (2.0 * precision * recall) / (precision + recall + eps)
        pixel_accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

        mean_slice_dice = float(np.mean(self.slice_dices)) if self.slice_dices else 0.0
        mean_slice_iou = float(np.mean(self.slice_ious)) if self.slice_ious else 0.0
        tumor_dice = float(np.mean(self.tumor_slice_dices)) if self.tumor_slice_dices else 0.0
        tumor_iou = float(np.mean(self.tumor_slice_ious)) if self.tumor_slice_ious else 0.0

        return {
            "dice": float(global_dice),
            "iou": float(global_iou),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "pixel_accuracy": float(pixel_accuracy),
            "mean_slice_dice": mean_slice_dice,
            "mean_slice_iou": mean_slice_iou,
            "tumor_positive_dice": tumor_dice,
            "tumor_positive_iou": tumor_iou,
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tn": int(self.tn),
            "n_slices": len(self.slice_dices),
            "n_tumor_slices": len(self.tumor_slice_dices),
        }
