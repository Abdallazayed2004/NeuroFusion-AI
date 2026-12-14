"""Page 5: Research Results, Dataset Analytics, and Ablation Study."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.cards import render_disclaimer, render_hero, render_kpi_card
from app.components.charts import plot_metric_comparison_bars, plot_training_curves_interactive
from app.components.sidebar import render_sidebar
from app.styles.theme import inject_theme
from app.utils.app_state import (
    load_ablation_results,
    load_comparison_results,
    load_dataset_summary,
    load_model_history,
)

st.set_page_config(page_title="Research Results | NeuroFusion AI", page_icon="🧪", layout="wide")
inject_theme()
render_sidebar()

render_hero(
    title="Research Findings & Ablation Study",
    subtitle="Dataset distribution, patient-level splits, benchmark results, controlled NeuroFusion ablation, and scientific limitations.",
    badge="ACADEMIC REPORT VIEW",
)
render_disclaimer()

summary = load_dataset_summary()
comp = load_comparison_results()
ablation = load_ablation_results()

st.markdown('<div class="nf-section-title">1. Dataset & Patient-Level Split Statistics</div>', unsafe_allow_html=True)
if summary:
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Patients", str(summary["total_patients"]), "100% unique TCGA cases")
    with s2:
        render_kpi_card("MRI Slices", f"{summary['total_slices']:,}", "256×256×3 (Pre/FLAIR/Post)")
    with s3:
        render_kpi_card("Tumor-Positive", f"{summary['tumor_positive_slices']:,}", f"{summary['tumor_positive_slice_pct']}% of all slices")
    with s4:
        render_kpi_card("Mean Tumor Area", f"{summary['mean_tumor_area_pct_when_present']}%", "High foreground imbalance")

    splits = summary.get("splits_summary", {})
    split_rows = []
    for sp in ("train", "val", "test"):
        info = splits.get(sp, {})
        split_rows.append(
            {
                "Split": sp.upper(),
                "Patients": info.get("patients", 0),
                "Total Slices": info.get("slices", 0),
                "Tumor-Positive Slices": info.get("tumor_slices", 0),
                "Empty-Mask Slices": info.get("empty_slices", 0),
            }
        )
    st.dataframe(split_rows, use_container_width=True, hide_index=True)
else:
    st.info("Dataset summary not yet generated. Run `python scripts/prepare_data.py`.")

st.markdown('<div class="nf-section-title">2. Held-Out Test Set Evaluation</div>', unsafe_allow_html=True)
if comp and comp.get("records"):
    st.dataframe(pd.DataFrame(comp["records"]), use_container_width=True, hide_index=True)
    best_key = comp.get("best_model_by_test_dice")
    top_row = comp["records"][0]
    st.success(
        f"Top-performing model by held-out Test Dice: **{top_row['Model']}** "
        f"(Dice = **{top_row['Test Dice']:.4f}**, IoU = **{top_row['Test IoU']:.4f}**, "
        f"Tumor-Slice Dice = **{top_row['Tumor-Slice Dice']:.4f}**)."
    )
else:
    st.warning("Primary model comparison results not yet available.")

st.markdown('<div class="nf-section-title">3. NeuroFusion Controlled Ablation Study</div>', unsafe_allow_html=True)
st.caption(
    "All three variants share the identical Residual-SE CNN backbone, data splits (seed=42), "
    "and training configuration, isolating the effect of Transformer global context and multi-scale gated fusion."
)
if ablation and ablation.get("records"):
    st.dataframe(pd.DataFrame(ablation["records"]), use_container_width=True, hide_index=True)
    st.plotly_chart(plot_metric_comparison_bars(ablation["records"]), use_container_width=True)

    ab_hist = {}
    for k in ("neurofusion_cnn_only", "neurofusion_no_multiscale", "neurofusion"):
        h = load_model_history(k)
        if h:
            ab_hist[k] = h
    if ab_hist:
        st.plotly_chart(plot_training_curves_interactive(ab_hist), use_container_width=True)
else:
    st.info("Ablation results not yet available (`artifacts/metrics/ablation_comparison.json`). Run `python scripts/run_ablation.py`.")

st.markdown('<div class="nf-section-title">4. Methodological Scope & Limitations</div>', unsafe_allow_html=True)
st.markdown(
    """
    - **2D Slice-Wise Formulation:** Models operate on individual 2D axial slices rather than 3D volumetric convolutions, omitting inter-slice Z-axis continuity.
    - **Single-Cohort Generalization:** Evaluated solely on the TCIA Low-Grade Glioma (LGG) cohort (110 patients); external validation on high-grade glioma (BraTS) or multi-vendor scanners is required before clinical claims.
    - **TransUNet Scope:** Uses a lightweight 2D TransUNet-inspired encoder-transformer hybrid trained from scratch rather than an ImageNet-pretrained ViT-B/16 backbone.
    - **Not a Diagnostic Tool:** Outputs represent binary foreground segmentation hypotheses on research MRI slices, not tumor grading, histopathology, or clinical decision support.
    """
)
