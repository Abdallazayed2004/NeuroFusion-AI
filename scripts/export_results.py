"""Export unified Markdown & JSON summary report of completed experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.utils import get_logger

logger = get_logger("neurofusion.export_results")


def main() -> None:
    cfg = load_config()
    metrics_dir = cfg.resolve_path(cfg.artifacts.metrics_dir)
    reports_dir = cfg.resolve_path(cfg.artifacts.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_file = cfg.resolve_path(cfg.data.dataset_summary_file)
    comp_file = metrics_dir / "model_comparison.json"
    ablation_file = metrics_dir / "ablation_comparison.json"

    dataset_summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    comp_data = json.loads(comp_file.read_text(encoding="utf-8")) if comp_file.exists() else {}
    ablation_data = json.loads(ablation_file.read_text(encoding="utf-8")) if ablation_file.exists() else {}

    bundle = {
        "dataset_summary": dataset_summary,
        "model_comparison": comp_data,
        "ablation_comparison": ablation_data,
    }
    out_json = reports_dir / "experiment_report.json"
    out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    lines = [
        "# NeuroFusion AI Experimental Results Report",
        "",
        "## Dataset Summary",
        f"- Dataset: {dataset_summary.get('dataset_name', 'N/A')}",
        f"- Total Patients: {dataset_summary.get('total_patients', 'N/A')}",
        f"- Total Slices: {dataset_summary.get('total_slices', 'N/A')}",
        f"- Tumor-Positive Slices: {dataset_summary.get('tumor_positive_slices', 'N/A')} ({dataset_summary.get('tumor_positive_slice_pct', 'N/A')}%)",
        "",
        "## Held-Out Test Set Model Comparison",
    ]
    if comp_data.get("table"):
        lines.append("| Model | Threshold | Test Dice | Test IoU | Precision | Recall | Specificity | Params | Inference (ms/slice) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in comp_data["table"]:
            lines.append(
                f"| {row['Model']} | {row['Threshold']:.2f} | {row['Test Dice']:.4f} | {row['Test IoU']:.4f} | "
                f"{row['Precision']:.4f} | {row['Recall']:.4f} | {row['Specificity']:.4f} | "
                f"{row['Parameters']:,} | {row['Inference (ms/slice)']:.2f} |"
            )
    else:
        lines.append("_No model comparison results available yet._")

    lines.extend(["", "## Ablation Study Results"])
    if ablation_data.get("table"):
        lines.append("| Variant | Test Dice | Test IoU | Precision | Recall | Params |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in ablation_data["table"]:
            lines.append(
                f"| {row['Model']} | {row['Test Dice']:.4f} | {row['Test IoU']:.4f} | "
                f"{row['Precision']:.4f} | {row['Recall']:.4f} | {row['Parameters']:,} |"
            )
    else:
        lines.append("_No ablation results available yet._")

    out_md = reports_dir / "experiment_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Exported reports to %s and %s", out_json, out_md)


if __name__ == "__main__":
    main()
