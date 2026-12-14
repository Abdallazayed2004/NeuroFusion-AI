"""Matplotlib and image overlay visualization helpers for segmentation and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    """Convert an MRI tensor or array (H, W) or (H, W, C) to uint8 [0, 255] RGB."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo > 1e-8:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def create_tumor_overlay(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    alpha: float = 0.42,
) -> np.ndarray:
    """Overlay predicted mask (cyan/red) and optional ground truth contour (lime) on MRI."""
    base = normalize_for_display(image).astype(np.float32) / 255.0
    pred = (np.asarray(pred_mask) > 0.5).astype(np.float32)

    overlay = base.copy()
    # Predicted region highlighted in warm coral-red
    pred_color = np.array([0.95, 0.25, 0.30], dtype=np.float32)
    mask_3d = pred[..., None]
    overlay = np.where(mask_3d > 0, (1.0 - alpha) * overlay + alpha * pred_color, overlay)

    if gt_mask is not None:
        gt = (np.asarray(gt_mask) > 0.5).astype(np.uint8)
        # Draw 1-pixel border for GT mask in bright green so overlap is clearly visible
        padded = np.pad(gt, 1, mode="constant")
        eroded = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        edge = (gt - eroded) > 0
        overlay[edge] = np.array([0.15, 0.95, 0.40], dtype=np.float32)

    return (np.clip(overlay, 0.0, 1.0) * 255.0).astype(np.uint8)


def create_probability_heatmap(prob_map: np.ndarray, colormap: str = "magma") -> np.ndarray:
    """Render a 2D probability map [0, 1] as an RGB uint8 heatmap."""
    probs = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    cmap = plt.get_cmap(colormap)
    rgba = cmap(probs)
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def save_training_curves(
    histories: Dict[str, Dict[str, List[float]]],
    output_path: str | Path,
) -> Path:
    """Plot train/val loss, val Dice, and val IoU curves across models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    colors = ["#38bdf8", "#a855f7", "#10b981", "#f59e0b", "#ef4444"]

    for idx, (model_name, hist) in enumerate(histories.items()):
        c = colors[idx % len(colors)]
        epochs = list(range(1, len(hist.get("train_loss", [])) + 1))
        if not epochs:
            continue
        axes[0].plot(epochs, hist["train_loss"], linestyle="--", color=c, alpha=0.6, label=f"{model_name} train")
        axes[0].plot(epochs, hist["val_loss"], linestyle="-", color=c, linewidth=2.0, label=f"{model_name} val")
        axes[1].plot(epochs, hist["val_dice"], color=c, linewidth=2.2, label=model_name)
        axes[2].plot(epochs, hist["val_iou"], color=c, linewidth=2.2, label=model_name)

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE + Dice Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Dice Score")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].set_title("Validation IoU Score")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("IoU")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_confusion_matrix_plot(
    cm: np.ndarray,
    model_name: str,
    output_path: str | Path,
) -> Path:
    """Save a normalized and raw pixel-level confusion matrix figure."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.maximum(row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Background (0)", "Tumor (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Pixel Confusion Matrix: {model_name}")

    for i in range(2):
        for j in range(2):
            pct = cm_norm[i, j] * 100.0
            cnt = int(cm_arr[i, j])
            txt_color = "white" if cm_norm[i, j] > 0.5 else "#0f172a"
            ax.text(
                j,
                i,
                f"{pct:.2f}%\n({cnt:,})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_segmentation_grid(
    samples: Sequence[Dict[str, np.ndarray]],
    output_path: str | Path,
    title: str = "Qualitative Test Predictions",
) -> Path:
    """Save a multi-row grid: MRI | Ground Truth | Predicted Mask | Probability | Overlay."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(samples)
    if n == 0:
        raise ValueError("Cannot save segmentation grid with zero samples.")

    fig, axes = plt.subplots(n, 5, figsize=(16, 3.2 * n), dpi=140)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "MRI Input (FLAIR)",
        "Ground Truth",
        "Predicted Mask",
        "Probability Map",
        "Overlay (Pred=Red, GT=Green)",
    ]
    for c_idx, col_title in enumerate(col_titles):
        axes[0, c_idx].set_title(col_title, fontsize=10, fontweight="bold")

    for r_idx, sample in enumerate(samples):
        img_disp = normalize_for_display(sample["image"])
        gt = sample["gt_mask"]
        pred = sample["pred_mask"]
        prob = sample["prob_map"]
        overlay = create_tumor_overlay(img_disp, pred, gt)

        axes[r_idx, 0].imshow(img_disp)
        axes[r_idx, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[r_idx, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[r_idx, 3].imshow(prob, cmap="magma", vmin=0, vmax=1)
        axes[r_idx, 4].imshow(overlay)

        row_label = sample.get("label", f"Sample {r_idx + 1}")
        axes[r_idx, 0].set_ylabel(str(row_label), fontsize=8)
        for c_idx in range(5):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
