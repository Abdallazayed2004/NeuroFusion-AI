"""Cross-model comparison table and chart generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.visualization import save_training_curves


def build_comparison_table(evaluations: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create a structured comparison table from model evaluation dictionaries."""
    rows = []
    for ev in evaluations:
        m = ev["metrics"]
        rows.append(
            {
                "Model": ev.get("display_name", ev["model_name"]),
                "model_key": ev["model_name"],
                "Threshold": round(float(ev.get("threshold", 0.5)), 2),
                "Test Dice": round(float(m["dice"]), 4),
                "Test IoU": round(float(m["iou"]), 4),
                "Precision": round(float(m["precision"]), 4),
                "Recall": round(float(m["recall"]), 4),
                "Specificity": round(float(m["specificity"]), 4),
                "F1 Score": round(float(m["f1"]), 4),
                "Pixel Acc (Supp.)": round(float(m["pixel_accuracy"]), 4),
                "Tumor-Slice Dice": round(float(m.get("tumor_positive_dice", 0.0)), 4),
                "Parameters": int(ev["total_params"]),
                "Size (MB)": float(ev["checkpoint_size_mb"]),
                "Inference (ms/slice)": float(ev["inference_ms_per_slice"]),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Test Dice", ascending=False).reset_index(drop=True)
    return df


def save_model_comparison_chart(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot bar chart comparing Dice, IoU, Precision, Recall, Specificity across models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        raise ValueError("Cannot plot comparison chart for empty dataframe.")

    metrics_cols = ["Test Dice", "Test IoU", "Precision", "Recall", "Specificity"]
    models = df["model_key"].tolist()
    x = np.arange(len(metrics_cols))
    width = 0.78 / max(1, len(models))
    palette = ["#38bdf8", "#a855f7", "#10b981", "#f59e0b", "#ef4444"]

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    for idx, model_key in enumerate(models):
        vals = df.loc[df["model_key"] == model_key, metrics_cols].values.flatten()
        offset = (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=model_key, color=palette[idx % len(palette)])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x, metrics_cols)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Set Segmentation Performance Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_comparison_report(
    evaluations: List[Dict[str, Any]],
    histories: Dict[str, Dict[str, List[float]]],
    metrics_dir: str | Path,
    figures_dir: str | Path,
    report_prefix: str = "model_comparison",
) -> Dict[str, Any]:
    """Save CSV/JSON comparison tables, bar chart, and training curve comparisons."""
    m_dir = Path(metrics_dir)
    f_dir = Path(figures_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    df = build_comparison_table(evaluations)
    csv_path = m_dir / f"{report_prefix}.csv"
    json_path = m_dir / f"{report_prefix}.json"
    df.to_csv(csv_path, index=False)

    best_model = df.iloc[0]["model_key"] if not df.empty else None
    payload = {
        "best_model_by_test_dice": best_model,
        "table": df.to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    bar_path = save_model_comparison_chart(df, f_dir / f"{report_prefix}_bars.png")
    curves_path = save_training_curves(histories, f_dir / f"{report_prefix}_training_curves.png")

    return {
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "bar_chart_path": str(bar_path),
        "training_curves_path": str(curves_path),
        "best_model_by_test_dice": best_model,
        "records": payload["table"],
    }
