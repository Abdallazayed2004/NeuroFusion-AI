"""Generate cross-model comparison tables and visualization figures from saved evaluations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.evaluation import generate_comparison_report
from src.utils import get_logger

logger = get_logger("neurofusion.compare_models")


def run_comparison(
    model_names: list[str],
    report_prefix: str = "model_comparison",
) -> dict:
    cfg = load_config()
    metrics_dir = cfg.resolve_path(cfg.artifacts.metrics_dir)
    figures_dir = cfg.resolve_path(cfg.artifacts.figures_dir)

    evaluations = []
    histories = {}
    for name in model_names:
        eval_file = metrics_dir / f"{name}_test_eval.json"
        hist_file = metrics_dir / f"{name}_history.json"
        if eval_file.exists():
            with open(eval_file, "r", encoding="utf-8") as f:
                evaluations.append(json.load(f))
        if hist_file.exists():
            with open(hist_file, "r", encoding="utf-8") as f:
                histories[name] = json.load(f).get("history", {})

    if not evaluations:
        raise FileNotFoundError(
            f"No evaluation JSON files found in {metrics_dir} for models {model_names}."
        )

    report = generate_comparison_report(
        evaluations=evaluations,
        histories=histories,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
        report_prefix=report_prefix,
    )
    logger.info(
        "Comparison report saved to %s (best model: %s)",
        report["csv_path"],
        report["best_model_by_test_dice"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated segmentation models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["unet", "transunet", "neurofusion"],
    )
    parser.add_argument("--prefix", type=str, default="model_comparison")
    args = parser.parse_args()

    report = run_comparison(args.models, report_prefix=args.prefix)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
