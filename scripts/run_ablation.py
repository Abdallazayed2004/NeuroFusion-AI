"""Run controlled ablation study on NeuroFusion variants using identical splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_models import run_comparison
from scripts.evaluate import evaluate_models
from scripts.train import train_single_model
from src.utils import get_logger

logger = get_logger("neurofusion.ablation")

ABLATION_MODELS = [
    "neurofusion_cnn_only",
    "neurofusion_no_multiscale",
    "neurofusion",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare NeuroFusion ablation variants.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--skip-full-if-exists", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    for m_name in ABLATION_MODELS:
        best_ckpt = ROOT / "artifacts" / "checkpoints" / f"{m_name}_best.pt"
        if args.skip_full_if_exists and m_name == "neurofusion" and best_ckpt.exists():
            logger.info("Reusing existing full NeuroFusion checkpoint at %s", best_ckpt)
            continue
        logger.info("Training ablation variant: %s", m_name)
        train_single_model(
            model_name=m_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            resume=args.resume,
        )

    evaluate_models(ABLATION_MODELS)
    report = run_comparison(ABLATION_MODELS, report_prefix="ablation_comparison")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
