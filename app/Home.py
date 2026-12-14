"""NeuroFusion AI — Home Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.cards import render_disclaimer, render_hero, render_kpi_card, status_pill
from app.components.sidebar import render_sidebar
from app.styles.theme import inject_theme
from app.utils.app_state import (
    get_checkpoint_status,
    has_remote_checkpoint,
    load_comparison_results,
    load_dataset_summary,
)
from src.config.model_configs import MODEL_DISPLAY_NAMES

st.set_page_config(
    page_title="NeuroFusion AI | Brain Tumor Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
render_sidebar()

render_hero(
    title="NeuroFusion AI",
    subtitle=(
        "Binary Brain Tumor Segmentation on TCIA Low-Grade Glioma (LGG) MRI using "
        "CNN Baseline (U-Net), TransUNet-Inspired, and Custom Hybrid Multi-Scale CNN–Transformer Architectures."
    ),
    badge="HYBRID CNN–TRANSFORMER SEGMENTATION SYSTEM",
)

render_disclaimer()

summary = load_dataset_summary()
comp = load_comparison_results()
ckpt_status = get_checkpoint_status()

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    n_pts = summary.get("total_patients", "—") if summary else "—"
    n_slices = f"{summary.get('total_slices', 0):,} slices" if summary else "Run prepare_data.py"
    render_kpi_card("TCIA LGG Cohort", f"{n_pts} Patients", n_slices)

with c2:
    if comp and comp.get("records"):
        top = comp["records"][0]
        render_kpi_card(
            "Best Test Dice",
            f"{top['Test Dice']:.4f}",
            f"Model: {top['model_key']} (IoU {top['Test IoU']:.4f})",
        )
    else:
        render_kpi_card("Best Test Dice", "Pending", "Run train.py & evaluate.py")

with c3:
    loaded_count = sum(
        1 for k in ("unet", "transunet", "neurofusion")
        if ckpt_status.get(k) is not None or has_remote_checkpoint(k)
    )
    render_kpi_card("Trained Models", f"{loaded_count} / 3", "U-Net · TransUNet · NeuroFusion")

with c4:
    if summary:
        pos_pct = summary.get("tumor_positive_slice_pct", 0.0)
        render_kpi_card(
            "Patient-Level Split",
            "70 / 15 / 15",
            f"Leakage Verified · {pos_pct}% Tumor Slices",
        )
    else:
        render_kpi_card("Patient-Level Split", "Not Built", "Seed = 42")

st.markdown('<div class="nf-section-title">Research Objective & System Architecture</div>', unsafe_allow_html=True)

col_left, col_right = st.columns([1.3, 1.0])
with col_left:
    st.markdown(
        """
        **Scientific Objective:** Investigate whether integrating Transformer-based global contextual
        self-attention with convolutional local feature extraction — and fusing global context across
        multi-scale skip connections — improves binary brain tumor segmentation over a pure CNN baseline
        on held-out patient MRI scans.

        **End-to-End Pipeline:**
        1. **Patient-Level Data Integrity:** Automatic image–mask pairing, binary `{0, 1}` mask normalization, and strict 70/15/15 patient-level splitting (zero slice leakage across splits).
        2. **Controlled Preprocessing & Augmentation:** `256 × 256` resizing, foreground-aware MRI channel z-score normalization, nearest-neighbor mask resizing, and training-only medical augmentations.
        3. **Three Distinct Architectures:** U-Net (CNN), TransUNet-Inspired (Bottleneck Transformer), and NeuroFusion (Residual-SE CNN + Transformer + Multi-Scale Gated Fusion).
        4. **Honest Evaluation & Explainability:** Held-out patient evaluation with Dice, IoU, Precision, Recall, Specificity, Attention Rollout, and Segmentation Grad-CAM.
        """
    )

with col_right:
    st.markdown("**Available Model Architectures**")
    descriptions = {
        "unet": "4-stage CNN encoder–decoder with BatchNorm, ReLU, MaxPool, and skip connections.",
        "transunet": "CNN encoder + 16×16 spatial tokenization + 4-layer Transformer bottleneck + U-Net decoder.",
        "neurofusion": "Residual-SE CNN + Transformer bottleneck + Cross-Scale Gated Fusion across skip stages.",
    }
    for key in ("unet", "transunet", "neurofusion"):
        local_ready = ckpt_status.get(key) is not None
        remote_ready = has_remote_checkpoint(key)
        ready = local_ready or remote_ready
        ready_lbl = "Checkpoint Ready" if local_ready else "Release Ready (Auto-Download)"
        st.markdown(
            f"""
            <div class="nf-card" style="margin-bottom:0.65rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong>{MODEL_DISPLAY_NAMES[key]}</strong>
                    {status_pill(ready, ready_lbl, "Checkpoint Missing")}
                </div>
                <div style="color:#94A3B8;font-size:0.85rem;margin-top:0.35rem;">{descriptions[key]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('<div class="nf-section-title">Actual Test Set Benchmark</div>', unsafe_allow_html=True)
if comp and comp.get("records"):
    st.dataframe(comp["records"], use_container_width=True, hide_index=True)
else:
    st.info(
        "No evaluation table found yet (`artifacts/metrics/model_comparison.json`). "
        "Run `python scripts/train.py` followed by `python scripts/evaluate.py` and `python scripts/compare_models.py`."
    )

st.markdown('<div class="nf-section-title">Navigate Workspace</div>', unsafe_allow_html=True)
nav_cols = st.columns(5)
with nav_cols[0]:
    st.page_link("pages/01_Segmentation.py", label="MRI Segmentation", icon="🔬", use_container_width=True)
with nav_cols[1]:
    st.page_link("pages/02_Model_Comparison.py", label="Model Comparison", icon="📊", use_container_width=True)
with nav_cols[2]:
    st.page_link("pages/03_Explainability.py", label="Explainability", icon="🧭", use_container_width=True)
with nav_cols[3]:
    st.page_link("pages/04_About_Project.py", label="Architecture & Docs", icon="🏗️", use_container_width=True)
with nav_cols[4]:
    st.page_link("pages/05_Research_Results.py", label="Research & Ablation", icon="🧪", use_container_width=True)
