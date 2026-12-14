"""Interactive Plotly charts for training histories, comparisons, and confusion matrices."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = {
    "unet": "#38BDF8",
    "transunet": "#A855F7",
    "neurofusion": "#10B981",
    "neurofusion_cnn_only": "#F59E0B",
    "neurofusion_no_multiscale": "#EC4899",
}


def plot_training_curves_interactive(histories: Dict[str, Dict[str, Any]]) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Loss (BCE + Dice)", "Validation Dice", "Validation IoU"),
    )
    for key, payload in histories.items():
        hist = payload.get("history", payload)
        epochs = list(range(1, len(hist.get("train_loss", [])) + 1))
        if not epochs:
            continue
        color = PALETTE.get(key, "#94A3B8")
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=hist["train_loss"],
                mode="lines",
                name=f"{key} (train)",
                line=dict(color=color, dash="dot", width=1.6),
                legendgroup=key,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=hist["val_loss"],
                mode="lines+markers",
                name=f"{key} (val)",
                line=dict(color=color, width=2.4),
                legendgroup=key,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=hist["val_dice"],
                mode="lines+markers",
                name=f"{key} dice",
                line=dict(color=color, width=2.4),
                showlegend=False,
                legendgroup=key,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=hist["val_iou"],
                mode="lines+markers",
                name=f"{key} iou",
                line=dict(color=color, width=2.4),
                showlegend=False,
                legendgroup=key,
            ),
            row=1,
            col=3,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.7)",
        height=420,
        margin=dict(l=30, r=20, t=50, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    )
    fig.update_yaxes(range=[0, 1], row=1, col=2)
    fig.update_yaxes(range=[0, 1], row=1, col=3)
    return fig


def plot_metric_comparison_bars(records: List[Dict[str, Any]]) -> go.Figure:
    metrics = ["Test Dice", "Test IoU", "Precision", "Recall", "Specificity", "Tumor-Slice Dice"]
    fig = go.Figure()
    for row in records:
        key = row["model_key"]
        fig.add_trace(
            go.Bar(
                name=row["Model"],
                x=metrics,
                y=[row.get(m, 0.0) for m in metrics],
                marker_color=PALETTE.get(key, "#38BDF8"),
                text=[f"{row.get(m, 0.0):.3f}" for m in metrics],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.7)",
        yaxis=dict(range=[0, 1.08], title="Score"),
        height=430,
        margin=dict(l=30, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22),
    )
    return fig


def plot_confusion_matrix_plotly(cm: List[List[int]], title: str) -> go.Figure:
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, np.maximum(row_sums, 1.0))
    labels = ["Background (0)", "Tumor (1)"]
    text = [
        [f"{norm[i, j]*100:.2f}%<br>({int(arr[i, j]):,})" for j in range(2)]
        for i in range(2)
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=norm,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            zmin=0,
            zmax=1,
            showscale=True,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Ground Truth",
        yaxis_autorange="reversed",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=30, r=20, t=45, b=35),
    )
    return fig
