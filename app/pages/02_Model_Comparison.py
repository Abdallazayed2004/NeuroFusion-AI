"""Page 2: Quantitative & Visual Model Comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.cards import render_disclaimer, render_hero
from app.components.charts import (
    plot_confusion_matrix_plotly,
    plot_metric_comparison_bars,
    plot_training_curves_interactive,
)
from app.components.sidebar import render_sidebar
from app.styles.theme import inject_theme
from app.utils.app_state import (
    get_project_config,
    load_comparison_results,
    load_model_history,
    load_model_test_eval,
)

st.set_page_config(page_title="Model Comparison | NeuroFusion AI", page_icon="📊", layout="wide")
inject_theme()
render_sidebar()

render_hero(
    title="Model Comparison & Training Dynamics",
    subtitle="Held-out test set evaluation across U-Net (CNN), TransUNet-Inspired, and NeuroFusion architectures.",
    badge="QUANTITATIVE BENCHMARK",
)
render_disclaimer()

comp = load_comparison_results()
cfg = get_project_config()
figures_dir = cfg.resolve_path(cfg.artifacts.figures_dir)

if comp and comp.get("records"):
    records = comp["records"]
    df = pd.DataFrame(records)
    st.markdown('<div class="nf-section-title">Held-Out Test Patients Comparison Table</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown('<div class="nf-section-title">Test Set Metric Breakdown</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_metric_comparison_bars(records), use_container_width=True)
else:
    st.warning("No saved comparison results found (`artifacts/metrics/model_comparison.json`). Run `scripts/evaluate.py` and `scripts/compare_models.py`.")

# Training curves from saved histories
histories = {}
for m in ("unet", "transunet", "neurofusion"):
    h = load_model_history(m)
    if h:
        histories[m] = h

if histories:
    st.markdown('<div class="nf-section-title">Training & Validation Curves</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_training_curves_interactive(histories), use_container_width=True)

# Confusion Matrices & Qualitative Grids
st.markdown('<div class="nf-section-title">Pixel-Level Confusion Matrices & Qualitative Test Predictions</div>', unsafe_allow_html=True)
evals = {m: load_model_test_eval(m) for m in ("unet", "transunet", "neurofusion")}
available_evals = {k: v for k, v in evals.items() if v is not None}

if available_evals:
    cm_cols = st.columns(len(available_evals))
    for col, (m_key, ev) in zip(cm_cols, available_evals.items()):
        with col:
            st.plotly_chart(
                plot_confusion_matrix_plotly(ev["confusion_matrix"], title=f"{m_key} Pixel Confusion Matrix"),
                use_container_width=True,
            )

    selected_qual = st.selectbox("Inspect Saved Qualitative Test Predictions", list(available_evals.keys()))
    qual_img = figures_dir / f"{selected_qual}_test_examples.png"
    if qual_img.exists():
        st.image(str(qual_img), caption=f"{selected_qual} — Held-Out Test Set Examples (Worst / Median / Best Dice)", use_container_width=True)
else:
    st.info("Evaluate trained models to view pixel confusion matrices and qualitative test grids.")
