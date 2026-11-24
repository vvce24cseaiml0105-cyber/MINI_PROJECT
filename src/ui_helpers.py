"""
UI components, styling injection, Plotly theme presets, and empty-state handlers for XAI-IDS.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any, Optional

from src.config import PALETTE


_SESSION_DEFAULTS = {
    "raw_df": None,
    "dataset_meta": None,
    "processed_data": None,
    "preprocessing_summary": None,
    "preprocessor": None,
    "model_trainer": None,
    "evaluation_metrics": None,
    "shap_manager": None,
    "perturbation_experiment": None,
    "feature_analysis_results": None,
    "attack_analysis_results": None,
    "robustness_analyzer": None,
    "statistical_results": list,
    "experiment_log": list,
}


def init_session_state():
    """Ensures every session key exists, so any page works even when opened directly
    (or after a server restart) instead of only after visiting app.py first."""
    for key, default in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default() if callable(default) else default


def apply_theme():
    """Injects professional cybersecurity research dark theme CSS."""
    init_session_state()
    css = f"""
    <style>
        /* Base page background and typography */
        .stApp {{
            background-color: {PALETTE['bg_main']};
            color: {PALETTE['text_primary']};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE['bg_sidebar']};
            border-right: 1px solid {PALETTE['border']};
        }}

        /* Cards and containers */
        .xai-card {{
            background-color: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            padding: 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        }}

        .xai-card-title {{
            font-size: 1.1rem;
            font-weight: 600;
            color: {PALETTE['accent_cyan']};
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        /* Metric badge */
        .metric-badge {{
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .badge-attack {{
            background-color: rgba(239, 68, 68, 0.2);
            color: {PALETTE['danger']};
            border: 1px solid {PALETTE['danger']};
        }}
        .badge-benign {{
            background-color: rgba(16, 185, 129, 0.2);
            color: {PALETTE['success']};
            border: 1px solid {PALETTE['success']};
        }}
        .badge-info {{
            background-color: rgba(6, 182, 212, 0.2);
            color: {PALETTE['accent_cyan']};
            border: 1px solid {PALETTE['accent_cyan']};
        }}
        .badge-warning {{
            background-color: rgba(245, 158, 11, 0.2);
            color: {PALETTE['warning']};
            border: 1px solid {PALETTE['warning']};
        }}

        /* Clean metric display */
        .metric-box {{
            background: {PALETTE['bg_card']};
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            padding: 1rem;
            text-align: center;
        }}
        .metric-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {PALETTE['accent_cyan']};
        }}
        .metric-label {{
            font-size: 0.85rem;
            color: {PALETTE['text_secondary']};
            margin-top: 0.25rem;
        }}

        /* Alert Callouts */
        .callout-box {{
            border-left: 4px solid {PALETTE['accent_cyan']};
            background-color: rgba(15, 23, 42, 0.6);
            padding: 0.75rem 1rem;
            border-radius: 0 6px 6px 0;
            margin: 0.75rem 0;
            font-size: 0.9rem;
            color: {PALETTE['text_secondary']};
        }}

        /* Buttons */
        .stButton>button {{
            background-color: {PALETTE['accent_blue']};
            color: white;
            border: none;
            border-radius: 6px;
            font-weight: 500;
            padding: 0.5rem 1.25rem;
            transition: all 0.15s ease;
        }}
        .stButton>button:hover {{
            background-color: #2563EB;
            box-shadow: 0 0 12px rgba(59, 130, 246, 0.5);
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_header(subtitle_override: Optional[str] = None):
    """Renders the standard XAI-IDS top banner."""
    sub = subtitle_override or "Evaluating explanation robustness under prediction-preserving feature perturbations."
    st.markdown(
        f"""
        <div style="padding-bottom: 1.25rem; border-bottom: 1px solid {PALETTE['border']}; margin-bottom: 1.5rem;">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <h1 style="margin: 0; font-size: 2.2rem; color: {PALETTE['text_primary']}; letter-spacing: -0.02em;">
                        <span style="color: {PALETTE['accent_cyan']};">XAI</span>-IDS
                    </h1>
                    <p style="margin: 0.2rem 0 0 0; font-size: 1.05rem; color: {PALETTE['accent_blue']}; font-weight: 500;">
                        Explainable AI for Network Intrusion Detection
                    </p>
                </div>
                <div style="text-align: right;">
                    <span class="metric-badge badge-info">Research Prototype</span>
                    <p style="margin: 0.25rem 0 0 0; font-size: 0.75rem; color: {PALETTE['text_muted']};">
                        CICIDS2017 &bull; XGBoost &bull; SHAP
                    </p>
                </div>
            </div>
            <p style="margin: 0.6rem 0 0 0; font-size: 0.92rem; color: {PALETTE['text_secondary']};">
                {sub}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(step_title: str, instruction: str, target_page: str):
    """Renders informative empty-state message when prerequisites have not yet run."""
    st.markdown(
        f"""
        <div class="xai-card" style="text-align: center; padding: 2.5rem 1.5rem;">
            <div style="font-size: 2.5rem; margin-bottom: 0.75rem;">🛡️</div>
            <h3 style="color: {PALETTE['accent_cyan']}; margin-bottom: 0.5rem;">{step_title} Required</h3>
            <p style="color: {PALETTE['text_secondary']}; max-width: 550px; margin: 0 auto 1.25rem auto; font-size: 0.95rem;">
                {instruction}
            </p>
            <p style="font-size: 0.85rem; color: {PALETTE['text_muted']};">
                Please navigate to <b>{target_page}</b> in the left sidebar to proceed.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_dark_plotly_layout(title: str = "", height: int = 400) -> go.Layout:
    """Returns a standardized dark Plotly layout compatible with dashboard palette."""
    return go.Layout(
        title=dict(text=title, font=dict(color=PALETTE["text_primary"], size=14)),
        paper_bgcolor="rgba(30, 41, 59, 0.4)",
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        font=dict(color=PALETTE["text_secondary"], family="Inter, sans-serif"),
        height=height,
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(
            gridcolor=PALETTE["border"],
            zerolinecolor=PALETTE["border"],
            tickfont=dict(color=PALETTE["text_muted"]),
        ),
        yaxis=dict(
            gridcolor=PALETTE["border"],
            zerolinecolor=PALETTE["border"],
            tickfont=dict(color=PALETTE["text_muted"]),
        ),
    )
