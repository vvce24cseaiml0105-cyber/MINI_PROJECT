"""
XAI-IDS: Main Streamlit Application Entrypoint & Executive Research Dashboard.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, get_dark_plotly_layout
from src.config import PALETTE, ERS_FORMULA_VERSION, ERS_DEFINITION_TITLE
from src.data_loader import generate_benchmark_cicids2017_dataset, compute_dataset_diagnostics

st.set_page_config(
    page_title="XAI-IDS | Explainable AI Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply global dark cybersecurity research design
apply_theme()

# Initialize session state stores
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "dataset_meta" not in st.session_state:
    st.session_state.dataset_meta = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None
if "preprocessing_summary" not in st.session_state:
    st.session_state.preprocessing_summary = None
if "preprocessor" not in st.session_state:
    st.session_state.preprocessor = None
if "model_trainer" not in st.session_state:
    st.session_state.model_trainer = None
if "evaluation_metrics" not in st.session_state:
    st.session_state.evaluation_metrics = None
if "shap_manager" not in st.session_state:
    st.session_state.shap_manager = None
if "perturbation_experiment" not in st.session_state:
    st.session_state.perturbation_experiment = None
if "feature_analysis_results" not in st.session_state:
    st.session_state.feature_analysis_results = None
if "attack_analysis_results" not in st.session_state:
    st.session_state.attack_analysis_results = None
if "statistical_results" not in st.session_state:
    st.session_state.statistical_results = []
if "experiment_log" not in st.session_state:
    st.session_state.experiment_log = []

# Top Banner
render_header()

# System Status Overview Cards
st.markdown("### 📊 Research Dashboard & Live System State")

c1, c2, c3, c4 = st.columns(4)

with c1:
    if st.session_state.raw_df is not None:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['success']};">{len(st.session_state.raw_df):,}</div>
                <div class="metric-label">Dataset Records Loaded</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    {st.session_state.dataset_meta.get('filename', 'Raw CSV')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['warning']};">0</div>
                <div class="metric-label">Dataset Status: Not Loaded</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    Upload CICIDS2017 CSV
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with c2:
    if st.session_state.processed_data is not None:
        p_data = st.session_state.processed_data
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['accent_cyan']};">{p_data['n_features']}</div>
                <div class="metric-label">Engineered Model Features</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    Train: {p_data['n_train']} | Test: {p_data['n_test']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['text_muted']};">--</div>
                <div class="metric-label">Preprocessing Status</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    Pending Pipeline Run
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with c3:
    if st.session_state.evaluation_metrics is not None:
        em = st.session_state.evaluation_metrics
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['success']};">{em['f1_score']:.3f}</div>
                <div class="metric-label">Model Test F1-Score</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    Acc: {em['accuracy']:.3f} | Rec: {em['recall']:.3f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['text_muted']};">--</div>
                <div class="metric-label">Model Classification Status</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    Model Not Yet Evaluated
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with c4:
    if st.session_state.feature_analysis_results is not None:
        f_res = st.session_state.feature_analysis_results
        sums = f_res.get("feature_summaries", [])
        mean_ers_list = [s["mean_ers"] for s in sums if s["mean_ers"] is not None]
        avg_ers = np.mean(mean_ers_list) if mean_ers_list else 0.0
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['accent_blue']};">{avg_ers:.3f}</div>
                <div class="metric-label">Mean Operational ERS</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    Across Tested Features
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="color: {PALETTE['text_muted']};">--</div>
                <div class="metric-label">Robustness Analysis</div>
                <div style="font-size: 0.75rem; color: {PALETTE['text_muted']}; margin-top: 4px;">
                    No Perturbation Suite Run
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br/>", unsafe_allow_html=True)

# Main Two-Column Layout
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("#### 🎯 Research Core & Methodology")
    st.markdown(
        r"""
        The **XAI-IDS** framework investigates a foundational question in Explainable Cybersecurity AI:
        
        > **Can a machine learning intrusion detection system produce unstable explanations even when its classification decision is preserved?**
        
        Standard accuracy, precision, and recall metrics evaluate classification boundaries, but they provide 
        **zero visibility** into whether the model relies on stable, invariant decision features or brittle correlations.
        
        Under **XAI-IDS**, we subject test records to controlled, observed-domain feature perturbations:
        1. We enforce domain feasibility constraints (e.g. valid port numbers, binary TCP flags, integer counts).
        2. We verify that the trained XGBoost model **preserves its original prediction** ($\hat{y}_{\text{pert}} = \hat{y}_{\text{orig}}$).
        3. We measure SHAP explanation vectors before and after perturbation using the operational **Explanation Robustness Score (ERS)**.
        """
    )

    st.markdown("#### 🔬 Research Pipeline")
    pipeline_html = f"""
    <div style="display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px;">
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            1. CICIDS2017 Dataset
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            2. Leakage-Free Preprocessing
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            3. XGBoost Binary Classifier
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            4. SHAP TreeExplainer
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            5. Constrained Perturbations
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            6. Prediction Preservation
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            7. Operational ERS Calculation
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            8. Statistical Tests (Cliff's d, U)
        </div>
        <div style="color: {PALETTE['accent_cyan']}; padding-top: 6px;">&rarr;</div>
        <div style="background: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; padding: 8px 12px; border-radius: 6px; font-size: 0.82rem;">
            9. Academic Report Export
        </div>
    </div>
    """
    st.markdown(pipeline_html, unsafe_allow_html=True)

with col_right:
    st.markdown("#### ⚡ Quick Actions & Data Onboarding")
    
    if st.session_state.raw_df is None:
        st.info("💡 No dataset is currently loaded in the session.")
        st.markdown(
            """
            You can either:
            - Navigate to **Dataset Explorer** in the sidebar to upload your own raw CICIDS2017 CSV file(s).
            - Or click the button below to load a **synthetic demo dataset** (1,500 generated flows that mimic the CICIDS2017 schema, with BENIGN / FTP-Patator / SSH-Patator labels). It is for testing the interface only; it is **not** CICIDS2017 data and must not be used for reported results.
            """
        )
        if st.button("🚀 Load Synthetic Demo Dataset (not real traffic)", use_container_width=True):
            with st.spinner("Generating synthetic demo dataset..."):
                bench_df = generate_benchmark_cicids2017_dataset(n_samples=1500, random_seed=42)
                st.session_state.raw_df = bench_df
                st.session_state.dataset_meta = {
                    "filename": "SYNTHETIC_demo_flows (not CICIDS2017)",
                    "file_size_bytes": bench_df.memory_usage(deep=True).sum(),
                    "file_size_mb": round(bench_df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
                    "total_rows_in_file": len(bench_df),
                    "loaded_rows": len(bench_df),
                    "total_columns": len(bench_df.columns),
                    "is_sampled": False,
                    "is_benchmark_sample": True,
                    "is_synthetic": True,
                }
                st.session_state.experiment_log.append(
                    f"Loaded SYNTHETIC demo dataset ({len(bench_df)} rows, {len(bench_df.columns)} columns)."
                )
            st.success("✅ Synthetic demo dataset loaded (interface testing only, not CICIDS2017). Proceed to Data Preprocessing.")
            st.rerun()
    else:
        st.success(f"✅ Active Dataset: **{st.session_state.dataset_meta.get('filename')}**")
        st.write(f"- Rows: **{len(st.session_state.raw_df):,}**")
        st.write(f"- Columns: **{len(st.session_state.raw_df.columns):,}**")
        if st.button("🔄 Reset / Unload Dataset"):
            st.session_state.raw_df = None
            st.session_state.dataset_meta = None
            st.session_state.processed_data = None
            st.session_state.model_trainer = None
            st.session_state.evaluation_metrics = None
            st.session_state.feature_analysis_results = None
            st.session_state.attack_analysis_results = None
            st.rerun()

    # Recent Audit Log
    st.markdown("#### 📝 Session Activity Log")
    if st.session_state.experiment_log:
        for entry in reversed(st.session_state.experiment_log[-6:]):
            st.markdown(f"- <span style='font-size:0.85rem; color:{PALETTE['text_secondary']};'>{entry}</span>", unsafe_allow_html=True)
    else:
        st.markdown(f"<span style='font-size:0.85rem; color:{PALETTE['text_muted']};'>No operations executed yet in this session.</span>", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    f"""
    <div style="font-size: 0.8rem; color: {PALETTE['text_muted']}; text-align: center;">
        XAI-IDS Academic Prototype &bull; ERS Definition: {ERS_DEFINITION_TITLE} ({ERS_FORMULA_VERSION}) &bull;
        Aligned with UN SDG 9 (Resilient Cyber-Infrastructure) &amp; SDG 16 (Auditable Institutions).
    </div>
    """,
    unsafe_allow_html=True,
)
