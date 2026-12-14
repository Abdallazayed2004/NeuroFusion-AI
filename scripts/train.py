"""Train U-Net, TransUNet, NeuroFusion, or ablation variants on identical patient splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_model_config, load_config
from src.data import (
    assert_no_patient_leakage,
    build_dataloaders,
    create_or_load_patient_splits,
    discover_dataset_records,
    split_records_by_patient,
)
from src.models import build_model
from src.training import SegmentationTrainer
from src.utils import ExperimentTracker, get_logger, seed_everything

logger = get_logger("neurofusion.train")


def train_single_model(
    model_name: str,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    num_workers: int | None = None,
    resume: bool = False,
    run_name: str | None = None,
    device_str: str | None = None,
) -> dict:
    cfg = load_config()
    seed_everything(cfg.seed)

    if epochs is not None:
        cfg.training.epochs = epochs
    if batch_size is not None:
        cfg.training.batch_size = batch_size
    if lr is not None:
        cfg.training.learning_rate = lr
    if num_workers is not None:
        cfg.training.num_workers = num_workers

    device = (
        torch.device(device_str)
        if device_str
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    raw_dir = cfg.resolve_path(cfg.data.raw_dir)
    splits_path = cfg.resolve_path(cfg.data.splits_file)

    records, _ = discover_dataset_records(raw_dir, validate_files=True)
    split_payload = create_or_load_patient_splits(
        records=records,
        splits_file=splits_path,
        train_ratio=cfg.data.split_ratios.train,
        val_ratio=cfg.data.split_ratios.val,
        test_ratio=cfg.data.split_ratios.test,
        seed=cfg.seed,
    )
    assert_no_patient_leakage(split_payload)
    train_recs, val_recs, test_recs = split_records_by_patient(records, split_payload)

    loaders = build_dataloaders(
        train_records=train_recs,
        val_records=val_recs,
        test_records=test_recs,
        image_size=cfg.data.image_size,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        foreground_oversample_prob=cfg.data.foreground_oversample_prob,
        seed=cfg.seed,
    )

    model_cfg = get_model_config(
        model_name,
        in_channels=cfg.data.in_channels,
        image_size=cfg.data.image_size,
    )
    model = build_model(model_cfg)

    tracker = ExperimentTracker(
        experiment_name=cfg.tracking.experiment_name,
        local_runs_file=cfg.resolve_path(cfg.tracking.local_runs_file),
        use_mlflow=cfg.tracking.use_mlflow,
    )

    trainer = SegmentationTrainer(
        model=model,
        model_cfg=model_cfg,
        project_cfg=cfg,
        device=device,
        run_name=run_name or model_name,
        tracker=tracker,
    )
    return trainer.fit(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=cfg.training.epochs,
        resume=resume,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuroFusion AI segmentation models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["unet", "transunet", "neurofusion"],
        help="Model names to train sequentially.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    for m_name in args.models:
        logger.info("========== Training %s ==========", m_name)
        train_single_model(
            model_name=m_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
            resume=args.resume,
            device_str=args.device,
        )


if __name__ == "__main__":
    main()
