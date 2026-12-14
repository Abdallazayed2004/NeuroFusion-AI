"""Page 1: Interactive 2D Brain MRI Tumor Segmentation Inference."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.cards import render_disclaimer, render_hero, render_kpi_card
from app.components.sidebar import render_sidebar
from app.styles.theme import inject_theme
from app.utils.app_state import (
    get_cached_predictor,
    get_checkpoint_status,
    get_held_out_test_samples,
)
from src.config.model_configs import MODEL_DISPLAY_NAMES
from src.inference.predictor import InvalidMRIInputError, load_and_validate_mri_image

st.set_page_config(page_title="MRI Segmentation | NeuroFusion AI", page_icon="🔬", layout="wide")
inject_theme()
render_sidebar()

render_hero(
    title="2D Brain MRI Tumor Segmentation",
    subtitle="Upload a 2D brain MRI slice (or select a held-out test patient slice) to run trained-model inference.",
    badge="INFERENCE WORKBENCH",
)
render_disclaimer()

ckpt_status = get_checkpoint_status()

ctrl_left, ctrl_right = st.columns([1.2, 1.0])
with ctrl_left:
    selected_model = st.selectbox(
        "Select Segmentation Architecture",
        options=["neurofusion", "transunet", "unet"],
        format_func=lambda k: MODEL_DISPLAY_NAMES[k],
    )
with ctrl_right:
    predictor, err_msg = get_cached_predictor(selected_model)
    default_thresh = predictor.threshold if predictor is not None else 0.5
    threshold = st.slider("Binary Probability Threshold", 0.10, 0.90, float(default_thresh), 0.05)
    min_pixels = st.slider("Min Connected Component (px, 0 = off)", 0, 200, 0, 10)

if predictor is None:
    st.error(
        f"**Real inference disabled for `{selected_model}` (Untrained / Missing Checkpoint).**\n\n"
        f"{err_msg}\n\n"
        "NeuroFusion AI never generates random or placeholder predictions. "
        "Train checkpoints via `python scripts/train.py` or configure remote model hosting."
    )
    st.stop()

st.success(
    f"Loaded trained checkpoint for **{MODEL_DISPLAY_NAMES[selected_model]}** "
    f"(epoch {predictor.checkpoint_meta.get('epoch', '?')}, best val Dice "
    f"{predictor.checkpoint_meta.get('best_val_dice', 0.0):.4f})."
)

source_mode = st.radio(
    "Input Source",
    options=["Upload MRI Image", "Held-Out Test Patient Sample"],
    horizontal=True,
)

image_rgb: np.ndarray | None = None
gt_mask_arr: np.ndarray | None = None
input_label = ""

if source_mode == "Upload MRI Image":
    up_col1, up_col2 = st.columns(2)
    with up_col1:
        uploaded_img = st.file_uploader(
            "Upload 2D MRI Slice (.png, .jpg, .tif, .bmp)",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        )
    with up_col2:
        uploaded_gt = st.file_uploader(
            "Optional Ground-Truth Binary Mask (only if available)",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        )

    if uploaded_img is not None:
        try:
            image_rgb = load_and_validate_mri_image(uploaded_img, filename=uploaded_img.name)
            input_label = uploaded_img.name
        except InvalidMRIInputError as exc:
            st.error(f"Invalid MRI image: {exc}")
            st.stop()

    if uploaded_gt is not None:
        try:
            gt_rgb = load_and_validate_mri_image(uploaded_gt, filename=uploaded_gt.name)
            gt_mask_arr = (gt_rgb[..., 0] > 0).astype(np.uint8)
        except InvalidMRIInputError as exc:
            st.warning(f"Ignoring invalid ground-truth mask: {exc}")
else:
    samples = get_held_out_test_samples(limit=40)
    if not samples:
        st.warning("Local dataset or patient_splits.json not available. Please upload an MRI image instead.")
    else:
        chosen_lbl = st.selectbox("Choose Held-Out Test Patient Slice", [s["label"] for s in samples])
        chosen = next(s for s in samples if s["label"] == chosen_lbl)
        image_rgb = load_and_validate_mri_image(chosen["image_path"])
        gt_raw = load_and_validate_mri_image(chosen["mask_path"])
        gt_mask_arr = (gt_raw[..., 0] > 0).astype(np.uint8)
        input_label = chosen["label"]

if image_rgb is None:
    st.info("Upload an MRI image or pick a held-out test slice above to run segmentation.")
    st.stop()

if st.button("Run Tumor Segmentation", type="primary", use_container_width=True):
    with st.spinner(f"Running {MODEL_DISPLAY_NAMES[selected_model]}..."):
        result = predictor.predict_array(
            image_rgb=image_rgb,
            gt_mask=gt_mask_arr,
            threshold=threshold,
            min_component_pixels=min_pixels,
        )
    st.session_state["last_seg_result"] = result
    st.session_state["last_seg_label"] = input_label

if "last_seg_result" in st.session_state:
    res = st.session_state["last_seg_result"]
    stats = res["statistics"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Inference Time", f"{res['inference_time_ms']:.2f} ms", f"Device: {predictor.device}")
    with m2:
        render_kpi_card("Tumor Area", f"{stats['tumor_coverage_pct']:.2f}%", f"{stats['tumor_pixels']:,} / {stats['total_pixels']:,} px")
    with m3:
        render_kpi_card("Mean Foreground Prob", f"{stats['mean_foreground_probability']:.3f}", f"Max prob: {stats['max_tumor_probability']:.3f}")
    with m4:
        render_kpi_card("Connected Regions", f"{stats['num_connected_regions']}", f"Confidence idx: {stats['model_confidence_index']:.3f}")

    st.markdown('<div class="nf-section-title">Segmentation Outputs</div>', unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.image(res["resized_input"], caption="1. Normalized MRI (256×256)", use_container_width=True)
    with p2:
        st.image((res["binary_mask"] * 255).astype(np.uint8), caption=f"2. Predicted Binary Mask (th={res['threshold']:.2f})", use_container_width=True)
    with p3:
        st.image(res["probability_heatmap"], caption="3. Pixel Probability Heatmap", use_container_width=True)
    with p4:
        cap = "4. Overlay (Red=Pred, Green=GT)" if res["gt_mask"] is not None else "4. Predicted Tumor Overlay"
        st.image(res["overlay"], caption=cap, use_container_width=True)

    if res["gt_metrics"] is not None:
        st.markdown('<div class="nf-section-title">Slice Metrics (Computed Against Supplied Ground Truth)</div>', unsafe_allow_html=True)
        gm = res["gt_metrics"]
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Slice Dice", f"{gm['mean_slice_dice']:.4f}")
        g2.metric("Slice IoU", f"{gm['mean_slice_iou']:.4f}")
        g3.metric("Precision", f"{gm['precision']:.4f}")
        g4.metric("Recall", f"{gm['recall']:.4f}")
        g5.metric("Specificity", f"{gm['specificity']:.4f}")
    else:
        st.caption("No ground-truth mask was provided, so Dice/IoU accuracy metrics are intentionally omitted.")

    # Export / Download Buttons
    st.markdown('<div class="nf-section-title">Export Results</div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)

    mask_buf = io.BytesIO()
    Image.fromarray((res["binary_mask"] * 255).astype(np.uint8)).save(mask_buf, format="PNG")
    d1.download_button(
        label="Download Binary Mask (PNG)",
        data=mask_buf.getvalue(),
        file_name=f"{res['model_name']}_predicted_mask.png",
        mime="image/png",
        use_container_width=True,
    )

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=150)
    axes[0].imshow(res["resized_input"])
    axes[0].set_title("Normalized MRI")
    axes[1].imshow(res["binary_mask"], cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Mask (th={res['threshold']:.2f})")
    axes[2].imshow(res["probability_heatmap"])
    axes[2].set_title("Probability Map")
    axes[3].imshow(res["overlay"])
    axes[3].set_title("Tumor Overlay")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"NeuroFusion AI | {res['model_name']} | {st.session_state.get('last_seg_label', '')}", fontsize=11)
    plt.tight_layout()
    vis_buf = io.BytesIO()
    fig.savefig(vis_buf, format="PNG", bbox_inches="tight")
    plt.close(fig)

    d2.download_button(
        label="Download 4-Panel Visualization (PNG)",
        data=vis_buf.getvalue(),
        file_name=f"{res['model_name']}_segmentation_panel.png",
        mime="image/png",
        use_container_width=True,
    )
