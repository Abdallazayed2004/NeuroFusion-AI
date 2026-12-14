"""Learning-rate scheduler utilities."""

from __future__ import annotations

import math

import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine",
    total_epochs: int = 20,
    warmup_epochs: int = 2,
    min_lr: float = 1e-6,
    base_lr: float = 3e-4,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build cosine annealing with linear warmup or plateau scheduler."""
    key = scheduler_type.lower().strip()
    if key == "cosine":
        min_ratio = min_lr / max(base_lr, 1e-12)

        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(max(1, warmup_epochs))
            progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if key == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, total_epochs // 3), gamma=0.5)

    raise ValueError(f"Unsupported scheduler_type: {scheduler_type}")
