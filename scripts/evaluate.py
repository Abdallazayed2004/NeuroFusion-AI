"""Evaluate trained models on the exact held-out test patients."""

from __future__ import annotations

import argparse
import json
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
from src.evaluation import evaluate_model_on_loader, optimize_threshold_on_validation
from src.inference import load_model_from_checkpoint
from src.utils import get_logger, seed_everything

logger = get_logger("neurofusion.evaluate")


def evaluate_models(
    model_names: list[str],
    optimize_threshold: bool | None = None,
    device_str: str | None = None,
) -> list[dict]:
    cfg = load_config()
    seed_everything(cfg.seed)
    device = (
        torch.device(device_str)
        if device_str
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_val_opt = (
        cfg.evaluation.optimize_threshold_on_val
        if optimize_threshold is None
        else optimize_threshold
    )

    records, _ = discover_dataset_records(cfg.resolve_path(cfg.data.raw_dir), validate_files=True)
    split_payload = create_or_load_patient_splits(
        records=records,
        splits_file=cfg.resolve_path(cfg.data.splits_file),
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
        foreground_oversample_prob=0.0,
        seed=cfg.seed,
    )

    ckpt_dir = cfg.resolve_path(cfg.artifacts.checkpoints_dir)
    metrics_dir = cfg.resolve_path(cfg.artifacts.metrics_dir)
    figures_dir = cfg.resolve_path(cfg.artifacts.figures_dir)

    results = []
    for name in model_names:
        ckpt_path = ckpt_dir / f"{name}_best.pt"
        if not ckpt_path.exists():
            logger.warning("Skipping '%s': checkpoint not found at %s", name, ckpt_path)
            continue

        model, _ = load_model_from_checkpoint(name, checkpoint_path=ckpt_path, cfg=cfg, device=device)
        threshold = cfg.evaluation.default_threshold
        val_sweep = []
        if use_val_opt:
            threshold, val_sweep = optimize_threshold_on_validation(
                model=model,
                val_loader=loaders["val"],
                device=device,
                thresholds=cfg.evaluation.threshold_grid,
                empty_mask_convention=cfg.evaluation.empty_mask_convention,
            )
            logger.info("[%s] Validation-frozen threshold: %.2f", name, threshold)

        ev = evaluate_model_on_loader(
            model=model,
            test_loader=loaders["test"],
            model_name=name,
            device=device,
            threshold=threshold,
            empty_mask_convention=cfg.evaluation.empty_mask_convention,
            figures_dir=figures_dir,
            metrics_dir=metrics_dir,
            checkpoint_path=ckpt_path,
            save_qualitative=True,
        )
        ev["display_name"] = get_model_config(name).display_name
        ev["val_threshold_sweep"] = val_sweep
        with open(metrics_dir / f"{name}_test_eval.json", "w", encoding="utf-8") as f:
            json.dump(ev, f, indent=2)
        results.append(ev)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models on held-out test patients.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["unet", "transunet", "neurofusion"],
    )
    parser.add_argument("--no-val-threshold-opt", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    evaluate_models(
        model_names=args.models,
        optimize_threshold=not args.no_val_threshold_opt,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
