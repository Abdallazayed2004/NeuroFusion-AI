"""Shared sidebar showing system status, checkpoint readiness, and runtime device."""

from __future__ import annotations

import streamlit as st
import torch

from app.utils.app_state import get_checkpoint_status, load_dataset_summary
from src.config.model_configs import MODEL_DISPLAY_NAMES


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### NeuroFusion AI")
        st.caption("Hybrid CNN–Transformer MRI Segmentation")
        st.divider()

        st.markdown("**Model Checkpoints**")
        ckpt_status = get_checkpoint_status()
        for key in ("unet", "transunet", "neurofusion"):
            ready = ckpt_status.get(key) is not None
            icon = "🟢" if ready else "🟡"
            short_name = MODEL_DISPLAY_NAMES[key].split("(")[0].strip()
            st.markdown(f"{icon} **{short_name}** — `{'Loaded' if ready else 'Missing'}`")

        st.divider()
        summary = load_dataset_summary()
        if summary:
            st.markdown("**Dataset Split (Patient-Level)**")
            splits = summary.get("splits_summary", {})
            st.caption(
                f"Train: {splits.get('train', {}).get('patients', 0)} pts | "
                f"Val: {splits.get('val', {}).get('patients', 0)} pts | "
                f"Test: {splits.get('test', {}).get('patients', 0)} pts"
            )
            st.caption(f"Total Slices: {summary.get('total_slices', 0):,}")

        device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        st.caption(f"Compute Device: `{device_label}`")
        st.divider()
        st.caption("Educational research prototype only. Not for clinical diagnosis.")
