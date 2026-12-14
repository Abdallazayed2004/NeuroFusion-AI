"""Segmentation loss functions: BCEWithLogits, Soft Dice, and Combined BCE + Dice."""

from __future__ import annotations

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss computed per-sample and averaged over the batch.

    Per-sample averaging handles class imbalance and empty ground-truth masks gracefully:
    when both prediction probability and ground truth are near zero, the smooth term
    keeps the Dice score near 1.0 (loss near 0.0) without division-by-zero instability.
    """

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1).float()

        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted combination of Binary Cross-Entropy with Logits and Soft Dice Loss."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-5,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__()
        if bce_weight < 0 or dice_weight < 0 or (bce_weight + dice_weight) <= 0:
            raise ValueError("bce_weight and dice_weight must be non-negative with positive sum.")
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight is not None else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        bce_val = self.bce(logits, targets_f)
        dice_val = self.dice(logits, targets_f)
        return self.bce_weight * bce_val + self.dice_weight * dice_val


def build_loss(
    loss_type: str = "bce_dice",
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    smooth: float = 1e-5,
) -> nn.Module:
    """Factory for supported segmentation loss functions."""
    key = loss_type.lower().strip()
    if key == "bce":
        return nn.BCEWithLogitsLoss()
    if key == "dice":
        return DiceLoss(smooth=smooth)
    if key == "bce_dice":
        return BCEDiceLoss(bce_weight=bce_weight, dice_weight=dice_weight, smooth=smooth)
    raise ValueError(f"Unsupported loss_type: {loss_type}")
