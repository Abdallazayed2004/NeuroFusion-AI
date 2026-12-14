"""Custom medical-AI dashboard styling for NeuroFusion AI."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    .nf-hero {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.14) 0%, rgba(99, 102, 241, 0.14) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.3rem;
    }
    .nf-hero-badge {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .nf-hero h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2.05rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .nf-hero p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.98rem;
        line-height: 1.5;
    }
    .nf-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 1.05rem 1.15rem;
        height: 100%;
    }
    .nf-card-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.3rem;
    }
    .nf-card-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .nf-card-sub {
        font-size: 0.8rem;
        color: #38BDF8;
        margin-top: 0.28rem;
    }
    .nf-pill-ready {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #34D399;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .nf-pill-missing {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #FBBF24;
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .nf-disclaimer {
        background: rgba(245, 158, 11, 0.08);
        border-left: 3px solid #F59E0B;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #FDE68A;
        margin: 0.8rem 0 1.2rem 0;
    }
    .nf-section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-top: 1.2rem;
        margin-bottom: 0.65rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        padding-bottom: 0.35rem;
    }
</style>
"""


def inject_theme() -> None:
    """Inject global custom CSS into the current Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
