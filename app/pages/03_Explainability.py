"""Page 3: Explainable AI — Attention Rollout, Feature Maps, and Segmentation Grad-CAM."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.cards import render_disclaimer, render_hero
from app.components.sidebar import render_sidebar
from app.styles.theme import inject_theme
from app.utils.app_state import get_cached_predictor, get_held_out_test_samples
from src.config.model_configs import MODEL_DISPLAY_NAMES
from src.explainability import (
    compute_segmentation_gradcam,
    extract_feature_activation_maps,
    extract_transformer_attention_maps,
    render_attention_overlay,
    render_feature_grid,
)
from src.inference.predictor import InvalidMRIInputError, load_and_validate_mri_image

st.set_page_config(page_title="Explainability | NeuroFusion AI", page_icon="🧭", layout="wide")
inject_theme()
render_sidebar()

render_hero(
    title="Explainable AI & Visual Interpretability",
    subtitle="Inspect Transformer Attention Rollout, multi-stage CNN/Fusion feature activations, and segmentation Grad-CAM.",
    badge="INTERPRETABILITY LAB",
)
render_disclaimer()

st.info(
    "**Scientific Interpretation Note:** Self-attention maps and Grad-CAM visualize internal "
    "network sensitivity and token interactions for a specific input slice. They explain model "
    "focus behavior and must **not** be interpreted as clinical proof or radiological causality."
)

col_m, col_s = st.columns([1.1, 1.2])
with col_m:
    model_key = st.selectbox(
        "Model to Inspect",
        options=["neurofusion", "transunet", "unet"],
        format_func=lambda k: MODEL_DISPLAY_NAMES[k],
    )
with col_s:
    source_mode = st.radio("MRI Slice Source", ["Held-Out Test Sample", "Upload MRI"], horizontal=True)

predictor, err_msg = get_cached_predictor(model_key)
if predictor is None:
    st.error(f"Checkpoint unavailable for `{model_key}`: {err_msg}")
    st.stop()

image_rgb: np.ndarray | None = None
gt_mask_arr: np.ndarray | None = None

if source_mode == "Held-Out Test Sample":
    samples = get_held_out_test_samples(limit=40)
    if samples:
        lbl = st.selectbox("Select Test Slice", [s["label"] for s in samples])
        chosen = next(s for s in samples if s["label"] == lbl)
        image_rgb = load_and_validate_mri_image(chosen["image_path"])
        gt_raw = load_and_validate_mri_image(chosen["mask_path"])
        gt_mask_arr = (gt_raw[..., 0] > 0).astype(np.uint8)
    else:
        st.warning("Local dataset not found; switch to 'Upload MRI'.")
else:
    up = st.file_uploader("Upload 2D MRI Slice", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
    if up is not None:
        try:
            image_rgb = load_and_validate_mri_image(up, filename=up.name)
        except InvalidMRIInputError as exc:
            st.error(f"Invalid MRI input: {exc}")
            st.stop()

if image_rgb is None:
    st.stop()

with st.spinner("Computing predictions, attention rollout, Grad-CAM, and feature maps..."):
    pred_res = predictor.predict_array(image_rgb, gt_mask=gt_mask_arr)
    inp_tensor = pred_res["input_tensor"].to(predictor.device)

    attn_res = extract_transformer_attention_maps(
        predictor.model,
        inp_tensor,
        target_size=(predictor.image_size, predictor.image_size),
    )
    feat_maps = extract_feature_activation_maps(
        predictor.model,
        inp_tensor,
        target_size=(predictor.image_size, predictor.image_size),
    )
    target_stage = "bottleneck_fused" if "bottleneck_fused" in feat_maps else (
        "transformer_bottleneck" if "transformer_bottleneck" in feat_maps else "enc4"
    )
    gradcam_res = compute_segmentation_gradcam(
        predictor.model,
        inp_tensor,
        target_stage=target_stage,
        target_size=(predictor.image_size, predictor.image_size),
    )

st.markdown('<div class="nf-section-title">Primary Visual Explanations</div>', unsafe_allow_html=True)
v1, v2, v3, v4 = st.columns(4)
with v1:
    st.image(pred_res["resized_input"], caption="Normalized MRI Input", use_container_width=True)
with v2:
    st.image(pred_res["overlay"], caption="Predicted Tumor Overlay", use_container_width=True)
with v3:
    if gradcam_res.get("available") and gradcam_res.get("cam") is not None:
        gcam_overlay = render_attention_overlay(pred_res["resized_input"], gradcam_res["cam"], colormap="turbo")
        st.image(gcam_overlay, caption=f"Segmentation Grad-CAM ({gradcam_res['stage']})", use_container_width=True)
    else:
        st.info("Grad-CAM unavailable for this layer.")
with v4:
    if attn_res.get("has_attention") and attn_res.get("rollout_map") is not None:
        rollout_overlay = render_attention_overlay(pred_res["resized_input"], attn_res["rollout_map"], colormap="jet")
        st.image(rollout_overlay, caption="Transformer Attention Rollout", use_container_width=True)
    else:
        st.info(attn_res.get("note", "No Transformer attention in this model."))

with st.expander("What do these visualizations represent?"):
    st.markdown(
        """
        - **Segmentation Grad-CAM:** Computes gradients of the summed predicted foreground tumor logits
          with respect to the target spatial feature map, weighting channels by global-average-pooled
          gradients to show which spatial regions contributed positively to tumor segmentation.
        - **Transformer Attention Rollout (TransUNet & NeuroFusion):** Aggregates multi-head self-attention
          matrices across all Transformer encoder layers (with residual identity connections) to visualize
          how global spatial tokens at the `16×16` bottleneck attend across the brain slice.
        - **U-Net (CNN Baseline):** Purely convolutional, so Attention Rollout is not applicable; Grad-CAM
          and multi-stage CNN feature activation maps illustrate its hierarchical local receptive fields.
        """
    )

if attn_res.get("has_attention") and attn_res.get("per_layer_maps"):
    st.markdown('<div class="nf-section-title">Per-Layer Transformer Self-Attention</div>', unsafe_allow_html=True)
    layer_cols = st.columns(len(attn_res["per_layer_maps"]))
    for col, l_info in zip(layer_cols, attn_res["per_layer_maps"]):
        with col:
            l_ov = render_attention_overlay(pred_res["resized_input"], l_info["map"], colormap="inferno")
            st.image(l_ov, caption=f"Layer {l_info['layer']}", use_container_width=True)

if feat_maps:
    st.markdown('<div class="nf-section-title">Multi-Stage Feature Activation Maps</div>', unsafe_allow_html=True)
    grid_img = render_feature_grid(pred_res["resized_input"], feat_maps, max_stages=6)
    st.image(grid_img, caption="Mean absolute channel activation across encoder / fusion / decoder stages", use_container_width=True)
