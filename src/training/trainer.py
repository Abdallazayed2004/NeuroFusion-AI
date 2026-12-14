"""Reusable, resumable PyTorch segmentation trainer with AMP and experiment logging."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config.config import ProjectConfig
from src.config.model_configs import ModelConfig
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.models.model_factory import get_model_summary
from src.training.early_stopping import EarlyStopping
from src.training.losses import build_loss
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.experiment_tracker import ExperimentTracker
from src.utils.logging import get_logger

logger = get_logger("neurofusion.trainer")


class SegmentationTrainer:
    """End-to-end training engine supporting AMP, checkpoint resuming, and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        model_cfg: ModelConfig,
        project_cfg: ProjectConfig,
        device: Optional[torch.device] = None,
        run_name: Optional[str] = None,
        tracker: Optional[ExperimentTracker] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model_cfg = model_cfg
        self.cfg = project_cfg
        self.run_name = run_name or model_cfg.name

        self.use_amp = bool(project_cfg.training.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.criterion = build_loss(
            loss_type="bce_dice",
            bce_weight=project_cfg.training.loss.bce_weight,
            dice_weight=project_cfg.training.loss.dice_weight,
            smooth=project_cfg.training.loss.smooth,
        ).to(self.device)

        self.optimizer = build_optimizer(
            self.model,
            learning_rate=project_cfg.training.learning_rate,
            weight_decay=project_cfg.training.weight_decay,
        )
        self.scheduler = build_scheduler(
            self.optimizer,
            scheduler_type=project_cfg.training.scheduler.type,
            total_epochs=project_cfg.training.epochs,
            warmup_epochs=project_cfg.training.scheduler.warmup_epochs,
            min_lr=project_cfg.training.min_lr,
            base_lr=project_cfg.training.learning_rate,
        )
        self.early_stopping = EarlyStopping(
            patience=project_cfg.training.early_stopping_patience,
            mode="max",
        )

        self.checkpoints_dir = project_cfg.resolve_path(project_cfg.artifacts.checkpoints_dir)
        self.metrics_dir = project_cfg.resolve_path(project_cfg.artifacts.metrics_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.best_ckpt_path = self.checkpoints_dir / f"{self.run_name}_best.pt"
        self.last_ckpt_path = self.checkpoints_dir / f"{self.run_name}_last.pt"
        self.history_path = self.metrics_dir / f"{self.run_name}_history.json"
        self.tracker = tracker

        self.history: Dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_dice": [],
            "val_dice": [],
            "train_iou": [],
            "val_iou": [],
            "lr": [],
            "epoch_time_sec": [],
        }
        self.start_epoch = 0
        self.best_val_dice = -1.0
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.total_elapsed_sec = 0.0

    def _save_checkpoint(self, path: Path, epoch: int, summary: Dict[str, Any]) -> None:
        payload = {
            "epoch": epoch,
            "model_name": self.model_cfg.name,
            "run_name": self.run_name,
            "model_config": asdict(self.model_cfg),
            "training_config": asdict(self.cfg.training),
            "model_summary": summary,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "early_stopping_state": self.early_stopping.state_dict(),
            "best_val_dice": self.best_val_dice,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "total_elapsed_sec": self.total_elapsed_sec,
            "history": self.history,
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "early_stopping_state" in ckpt:
            self.early_stopping.load_state_dict(ckpt["early_stopping_state"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        self.best_epoch = int(ckpt.get("best_epoch", 0))
        self.total_elapsed_sec = float(ckpt.get("total_elapsed_sec", 0.0))
        self.history = ckpt.get("history", self.history)
        logger.info("Resumed '%s' from epoch %d (best val Dice=%.4f)", self.run_name, self.start_epoch, self.best_val_dice)

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.model.train(mode=train)
        running_loss = 0.0
        n_batches = 0
        acc = SegmentationMetricsAccumulator(
            threshold=self.cfg.evaluation.default_threshold,
            empty_mask_convention=self.cfg.evaluation.empty_mask_convention,
        )

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                masks = batch["mask"].to(self.device, non_blocking=True)

                if train:
                    self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(images)
                    loss = self.criterion(logits, masks)

                if train:
                    self.scaler.scale(loss).backward()
                    if self.cfg.training.grad_clip_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            max_norm=self.cfg.training.grad_clip_norm,
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                probs = torch.sigmoid(logits.detach()).cpu().numpy()
                targets_np = masks.detach().cpu().numpy()
                acc.update(probs, targets_np)
                running_loss += float(loss.detach().item())
                n_batches += 1

        summary = acc.compute()
        summary["loss"] = running_loss / max(1, n_batches)
        return summary

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: Optional[int] = None,
        resume: bool = False,
    ) -> Dict[str, Any]:
        total_epochs = epochs or self.cfg.training.epochs
        if resume and self.last_ckpt_path.exists():
            self.load_checkpoint(self.last_ckpt_path)

        model_summary = get_model_summary(
            self.model,
            input_shape=(1, self.model_cfg.in_channels, self.cfg.data.image_size, self.cfg.data.image_size),
            device=self.device,
        )

        if self.tracker is not None:
            self.tracker.start_run(
                run_name=self.run_name,
                params={
                    "model_name": self.model_cfg.name,
                    "display_name": self.model_cfg.display_name,
                    "total_params": model_summary["total_params"],
                    "trainable_params": model_summary["trainable_params"],
                    "epochs": total_epochs,
                    "batch_size": self.cfg.training.batch_size,
                    "learning_rate": self.cfg.training.learning_rate,
                    "weight_decay": self.cfg.training.weight_decay,
                    "bce_weight": self.cfg.training.loss.bce_weight,
                    "dice_weight": self.cfg.training.loss.dice_weight,
                    "device": str(self.device),
                    "amp": self.use_amp,
                },
            )

        logger.info(
            "Starting training '%s' (%s params, device=%s, amp=%s, epochs=%d..%d)",
            self.run_name,
            f"{model_summary['total_params']:,}",
            self.device,
            self.use_amp,
            self.start_epoch + 1,
            total_epochs,
        )

        for epoch in range(self.start_epoch, total_epochs):
            t0 = time.perf_counter()
            train_res = self._run_epoch(train_loader, train=True)
            val_res = self._run_epoch(val_loader, train=False)
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.scheduler.step()
            epoch_sec = time.perf_counter() - t0
            self.total_elapsed_sec += epoch_sec

            self.history["train_loss"].append(round(train_res["loss"], 6))
            self.history["val_loss"].append(round(val_res["loss"], 6))
            self.history["train_dice"].append(round(train_res["dice"], 6))
            self.history["val_dice"].append(round(val_res["dice"], 6))
            self.history["train_iou"].append(round(train_res["iou"], 6))
            self.history["val_iou"].append(round(val_res["iou"], 6))
            self.history["lr"].append(current_lr)
            self.history["epoch_time_sec"].append(round(epoch_sec, 2))

            improved = self.early_stopping.step(val_res["dice"])
            if val_res["dice"] > self.best_val_dice:
                self.best_val_dice = float(val_res["dice"])
                self.best_val_loss = float(val_res["loss"])
                self.best_epoch = epoch + 1
                self._save_checkpoint(self.best_ckpt_path, epoch, model_summary)

            self._save_checkpoint(self.last_ckpt_path, epoch, model_summary)
            self._save_history(model_summary, completed_epochs=epoch + 1, total_epochs=total_epochs)

            if self.tracker is not None:
                self.tracker.log_metrics(
                    {
                        "train_loss": train_res["loss"],
                        "val_loss": val_res["loss"],
                        "train_dice": train_res["dice"],
                        "val_dice": val_res["dice"],
                        "val_iou": val_res["iou"],
                        "lr": current_lr,
                    },
                    step=epoch + 1,
                )

            logger.info(
                "[%s] Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f | train_dice=%.4f val_dice=%.4f val_iou=%.4f | lr=%.2e | %.1fs%s",
                self.run_name,
                epoch + 1,
                total_epochs,
                train_res["loss"],
                val_res["loss"],
                train_res["dice"],
                val_res["dice"],
                val_res["iou"],
                current_lr,
                epoch_sec,
                " *" if improved else "",
            )

            if self.early_stopping.should_stop:
                logger.info("[%s] Early stopping triggered at epoch %d.", self.run_name, epoch + 1)
                break

        result = self._save_history(
            model_summary,
            completed_epochs=len(self.history["train_loss"]),
            total_epochs=total_epochs,
        )
        if self.tracker is not None:
            self.tracker.log_artifact("best_checkpoint", self.best_ckpt_path)
            self.tracker.log_artifact("history_json", self.history_path)
            self.tracker.end_run(
                final_metrics={
                    "best_val_dice": self.best_val_dice,
                    "best_val_loss": self.best_val_loss,
                    "best_epoch": self.best_epoch,
                    "completed_epochs": len(self.history["train_loss"]),
                },
                status="completed",
            )
        return result

    def _save_history(
        self,
        model_summary: Dict[str, Any],
        completed_epochs: int,
        total_epochs: int,
    ) -> Dict[str, Any]:
        payload = {
            "run_name": self.run_name,
            "model_name": self.model_cfg.name,
            "display_name": self.model_cfg.display_name,
            "architecture_type": self.model_cfg.architecture_type,
            "model_summary": model_summary,
            "model_config": asdict(self.model_cfg),
            "training_config": asdict(self.cfg.training),
            "completed_epochs": completed_epochs,
            "target_epochs": total_epochs,
            "best_epoch": self.best_epoch,
            "best_val_dice": round(self.best_val_dice, 6),
            "best_val_loss": round(self.best_val_loss, 6),
            "total_duration_sec": round(self.total_elapsed_sec, 2),
            "best_checkpoint": str(self.best_ckpt_path),
            "last_checkpoint": str(self.last_ckpt_path),
            "history": self.history,
        }
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload
