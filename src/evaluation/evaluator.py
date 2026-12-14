"""Model evaluation pipeline on validation and held-out test patients."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import SegmentationMetricsAccumulator, _slice_dice_and_iou
from src.utils.logging import get_logger
from src.utils.visualization import save_confusion_matrix_plot, save_segmentation_grid

logger = get_logger("neurofusion.evaluator")


@torch.no_grad()
def _collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, Any]], float]:
    model.eval()
    probs_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []

    total_infer_sec = 0.0
    total_images = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].cpu().numpy()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_sec += time.perf_counter() - t0

        probs = torch.sigmoid(logits).cpu().numpy()
        total_images += images.shape[0]

        for i in range(images.shape[0]):
            probs_list.append(probs[i, 0])
            targets_list.append(masks[i, 0])
            meta_list.append(
                {
                    "patient_id": batch["patient_id"][i] if "patient_id" in batch else "unknown",
                    "slice_name": batch["slice_name"][i] if "slice_name" in batch else f"slice_{i}",
                    "image": batch["image"][i].cpu().numpy(),
                }
            )

    avg_ms_per_image = (total_infer_sec / max(1, total_images)) * 1000.0
    return probs_list, targets_list, meta_list, avg_ms_per_image


def optimize_threshold_on_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    thresholds: Sequence[float] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
    empty_mask_convention: str = "both_empty_is_one",
) -> tuple[float, List[Dict[str, float]]]:
    """Select the probability threshold maximizing validation global Dice."""
    probs_list, targets_list, _, _ = _collect_predictions(model, val_loader, device)
    probs_arr = np.stack(probs_list, axis=0)
    targets_arr = np.stack(targets_list, axis=0)

    sweep: List[Dict[str, float]] = []
    best_thresh = 0.5
    best_dice = -1.0

    for th in thresholds:
        acc = SegmentationMetricsAccumulator(
            threshold=float(th),
            empty_mask_convention=empty_mask_convention,
        )
        acc.update(probs_arr, targets_arr)
        res = acc.compute()
        sweep.append({"threshold": float(th), "val_dice": res["dice"], "val_iou": res["iou"]})
        if res["dice"] > best_dice:
            best_dice = res["dice"]
            best_thresh = float(th)

    return best_thresh, sweep


def evaluate_model_on_loader(
    model: nn.Module,
    test_loader: DataLoader,
    model_name: str,
    device: torch.device,
    threshold: float = 0.5,
    empty_mask_convention: str = "both_empty_is_one",
    figures_dir: Optional[str | Path] = None,
    metrics_dir: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    save_qualitative: bool = True,
) -> Dict[str, Any]:
    """Evaluate a trained model on held-out test patients and export artifacts."""
    probs_list, targets_list, meta_list, avg_ms = _collect_predictions(model, test_loader, device)
    probs_arr = np.stack(probs_list, axis=0)
    targets_arr = np.stack(targets_list, axis=0)

    acc = SegmentationMetricsAccumulator(
        threshold=threshold,
        empty_mask_convention=empty_mask_convention,
    )
    acc.update(probs_arr, targets_arr)
    metrics = acc.compute()
    cm = acc.confusion_matrix()

    # Per-patient aggregation (micro pixel Dice per patient)
    patient_bins: Dict[str, Dict[str, int]] = {}
    sample_records = []
    for idx, meta in enumerate(meta_list):
        pid = str(meta["patient_id"])
        pred_bin = probs_arr[idx] >= threshold
        gt_bin = targets_arr[idx] >= 0.5
        tp = int(np.logical_and(pred_bin, gt_bin).sum())
        fp = int(np.logical_and(pred_bin, ~gt_bin).sum())
        fn = int(np.logical_and(~pred_bin, gt_bin).sum())
        if pid not in patient_bins:
            patient_bins[pid] = {"tp": 0, "fp": 0, "fn": 0, "slices": 0, "tumor_slices": 0}
        patient_bins[pid]["tp"] += tp
        patient_bins[pid]["fp"] += fp
        patient_bins[pid]["fn"] += fn
        patient_bins[pid]["slices"] += 1
        if int(gt_bin.sum()) > 0:
            patient_bins[pid]["tumor_slices"] += 1

        d_slice, _ = _slice_dice_and_iou(pred_bin, gt_bin, empty_mask_convention=empty_mask_convention)
        sample_records.append(
            {
                "idx": idx,
                "patient_id": pid,
                "slice_name": meta["slice_name"],
                "gt_pixels": int(gt_bin.sum()),
                "pred_pixels": int(pred_bin.sum()),
                "slice_dice": 0.0 if np.isnan(d_slice) else float(d_slice),
            }
        )

    patient_metrics: List[Dict[str, Any]] = []
    for pid, counts in sorted(patient_bins.items()):
        p_dice = (2.0 * counts["tp"]) / max(1.0, 2.0 * counts["tp"] + counts["fp"] + counts["fn"])
        patient_metrics.append(
            {
                "patient_id": pid,
                "dice": round(float(p_dice), 4),
                "slices": counts["slices"],
                "tumor_slices": counts["tumor_slices"],
            }
        )

    total_params = sum(p.numel() for p in model.parameters())
    ckpt_size_mb = (
        round(Path(checkpoint_path).stat().st_size / (1024**2), 3)
        if checkpoint_path and Path(checkpoint_path).exists()
        else round((total_params * 4) / (1024**2), 3)
    )

    result: Dict[str, Any] = {
        "model_name": model_name,
        "threshold": float(threshold),
        "empty_mask_convention": empty_mask_convention,
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "total_params": total_params,
        "checkpoint_size_mb": ckpt_size_mb,
        "inference_ms_per_slice": round(avg_ms, 3),
        "patient_metrics": patient_metrics,
    }

    if figures_dir is not None:
        fig_root = Path(figures_dir)
        fig_root.mkdir(parents=True, exist_ok=True)
        cm_path = save_confusion_matrix_plot(
            cm, model_name=model_name, output_path=fig_root / f"{model_name}_confusion_matrix.png"
        )
        result["confusion_matrix_figure"] = str(cm_path)

        if save_qualitative:
            # Select representative tumor-positive slices: highest Dice, median Dice, lowest Dice
            tumor_recs = [r for r in sample_records if r["gt_pixels"] > 0]
            tumor_recs.sort(key=lambda r: r["slice_dice"])
            chosen = []
            if len(tumor_recs) >= 4:
                indices = [0, len(tumor_recs) // 3, (2 * len(tumor_recs)) // 3, len(tumor_recs) - 1]
                chosen = [tumor_recs[i] for i in indices]
            else:
                chosen = tumor_recs[:4] if tumor_recs else sample_records[:4]

            grid_samples = []
            for r in chosen:
                idx = r["idx"]
                grid_samples.append(
                    {
                        "image": meta_list[idx]["image"],
                        "gt_mask": (targets_arr[idx] >= 0.5).astype(np.float32),
                        "pred_mask": (probs_arr[idx] >= threshold).astype(np.float32),
                        "prob_map": probs_arr[idx],
                        "label": f"{r['slice_name']}\nDice={r['slice_dice']:.3f}",
                    }
                )
            if grid_samples:
                grid_path = save_segmentation_grid(
                    grid_samples,
                    output_path=fig_root / f"{model_name}_test_examples.png",
                    title=f"{model_name} - Held-Out Test Set Segmentation Examples",
                )
                result["qualitative_figure"] = str(grid_path)

    if metrics_dir is not None:
        m_root = Path(metrics_dir)
        m_root.mkdir(parents=True, exist_ok=True)
        eval_file = m_root / f"{model_name}_test_eval.json"
        with open(eval_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        result["evaluation_json"] = str(eval_file)

    logger.info(
        "[Eval:%s] Dice=%.4f | IoU=%.4f | Prec=%.4f | Rec=%.4f | Spec=%.4f | %.2f ms/slice",
        model_name,
        metrics["dice"],
        metrics["iou"],
        metrics["precision"],
        metrics["recall"],
        metrics["specificity"],
        avg_ms,
    )
    return result
