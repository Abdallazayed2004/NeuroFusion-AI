"""Page 4: Architecture Details & System Engineering Overview."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.cards import render_disclaimer, render_hero
from app.components.sidebar import render_sidebar
from app.styles.theme import inject_theme
from src.config.model_configs import MODEL_REGISTRY_CONFIGS
from src.models import build_model, get_model_summary

st.set_page_config(page_title="About Project | NeuroFusion AI", page_icon="🏗️", layout="wide")
inject_theme()
render_sidebar()

render_hero(
    title="Architectures & Engineering Design",
    subtitle="Detailed breakdown of U-Net, TransUNet-Inspired, and NeuroFusion architectures, loss design, and leakage safeguards.",
    badge="TECHNICAL DOCUMENTATION",
)
render_disclaimer()

st.markdown('<div class="nf-section-title">Live PyTorch Model Architecture Summaries</div>', unsafe_allow_html=True)
rows = []
for key in ("unet", "transunet", "neurofusion", "neurofusion_cnn_only", "neurofusion_no_multiscale"):
    m = build_model(key)
    s = get_model_summary(m, input_shape=(1, 3, 256, 256), device="cpu")
    rows.append(
        {
            "Key": key,
            "Name": MODEL_REGISTRY_CONFIGS[key].display_name,
            "Input Shape": str(s["input_shape"]),
            "Output Shape": str(s["output_shape"]),
            "Total Params": f"{s['total_params']:,}",
            "Trainable Params": f"{s['trainable_params']:,}",
            "Est. Weight Size (MB)": s["estimated_size_mb"],
        }
    )
st.dataframe(rows, use_container_width=True, hide_index=True)

st.markdown('<div class="nf-section-title">Architectural Comparison</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        """
        #### 1. U-Net (CNN Baseline)
        - **Reference:** Ronneberger et al. (MICCAI 2015)
        - **Design:** 4-stage `DoubleConv` (`Conv3×3 + BN + ReLU`) encoder with `MaxPool2d`, `512`-channel bottleneck, and `ConvTranspose2d` decoder with skip concatenations.
        - **Strength:** Strong local boundary inductive bias and fast inference.
        - **Limitation:** Receptive field grows only locally per convolution layer.
        """
    )
with c2:
    st.markdown(
        """
        #### 2. TransUNet-Inspired
        - **Reference:** Inspired by Chen et al. (2021) — lightweight 2D implementation trained from scratch.
        - **Design:** CNN encoder downsamples `256×256` to `16×16` (`256` spatial tokens), adds learnable positional embeddings, applies 4 Pre-LN `MultiheadAttention` Transformer blocks, reshapes to 2D, and decodes with CNN skip connections.
        - **Role:** Tests bottleneck global self-attention.
        """
    )
with c3:
    st.markdown(
        """
        #### 3. NeuroFusion (Proposed Hybrid)
        - **Encoder:** Residual blocks with Squeeze-and-Excitation (`ResidualSEBlock`) to weight diagnostic MRI contrast channels.
        - **Global Context:** 4-layer Transformer bottleneck encoding global anatomical symmetry.
        - **Multi-Scale Gated Fusion:** `CrossScaleGatedFusion` projects and injects Transformer global context into higher-resolution encoder skips (`32×32`, `64×64`) via learned spatial-channel gating before progressive bilinear decoding.
        """
    )

st.markdown('<div class="nf-section-title">Training & Loss Methodology</div>', unsafe_allow_html=True)
st.markdown(
    r"""
    - **Primary Loss:** Combined `0.5 × BCEWithLogitsLoss + 0.5 × Soft Dice Loss`, balancing pixel-level calibration with class-imbalance-aware region overlap (tumor pixels average ~2.95% of tumor-positive slices).
    - **Optimization:** `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), linear warmup + cosine annealing schedule, gradient clipping (`max_norm = 1.0`), mixed precision (`AMP`) on CUDA, and early stopping (`patience = 6` on validation Dice).
    - **Data Leakage Prevention:** Patient-level `70 / 15 / 15` stratified split (`seed = 42`) verified automatically across both `case_id` and `patient_id`. Validation-only threshold selection frozen prior to test evaluation.
    """
)
