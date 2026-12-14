"""Reusable KPI cards, status badges, and disclaimers."""

from __future__ import annotations

import streamlit as st


def render_hero(title: str, subtitle: str, badge: str = "NEUROFUSION AI RESEARCH PLATFORM") -> None:
    st.markdown(
        f"""
        <div class="nf-hero">
            <div class="nf-hero-badge">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="nf-card-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="nf-card">
            <div class="nf-card-label">{label}</div>
            <div class="nf-card-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        """
        <div class="nf-disclaimer">
            <strong>Research Prototype Notice:</strong> NeuroFusion AI is an academic deep learning
            prototype evaluated on the TCIA LGG MRI Segmentation dataset for binary tumor region
            segmentation only. It is <strong>not</strong> clinically validated and must not be used
            for diagnosis, tumor grading, or treatment decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(ready: bool, ready_label: str = "Checkpoint Ready", missing_label: str = "Not Trained") -> str:
    cls = "nf-pill-ready" if ready else "nf-pill-missing"
    txt = ready_label if ready else missing_label
    return f'<span class="{cls}">{txt}</span>'
