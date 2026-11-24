"""
Page 7: Explanation Robustness Score (ERS) Feature-Wise Analysis for XAI-IDS.
Comparative evaluation of explanation stability across key network flow features (Destination Port, TCP flags).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, render_empty_state, get_dark_plotly_layout
from src.config import PALETTE, SYNOPSIS_KEY_FEATURES, ERS_DEFINITION_TITLE, ERS_FORMULA_VERSION
from src.attack_analysis import RobustnessAnalyzer
from src.ers import explain_ers_score_meaning
from src.validation import format_rate, rate_to_percent

st.set_page_config(page_title="ERS Analysis | XAI-IDS", page_icon="⚖️", layout="wide")
apply_theme()
render_header("Feature-Wise Explanation Robustness Analysis (ERS)")

if st.session_state.model_trainer is None or st.session_state.shap_manager is None:
    render_empty_state(
        step_title="Model & SHAP Initialization",
        instruction="Please train the model before conducting feature-wise ERS analysis.",
        target_page="3_Model_Training",
    )
    st.stop()

split_data = st.session_state.processed_data
X_test = split_data["X_test"]
pert_exp = st.session_state.perturbation_experiment

if st.session_state.robustness_analyzer is None:
    rob_analyzer = RobustnessAnalyzer(pert_exp)
    st.session_state.robustness_analyzer = rob_analyzer
else:
    rob_analyzer = st.session_state.robustness_analyzer

st.markdown("### ⚖️ Operational ERS Definition & Mathematical Formulation")
st.markdown(
    f"""
    <div class="xai-card">
        <div class="xai-card-title">📐 {ERS_DEFINITION_TITLE}</div>
        <div style="font-family: monospace; font-size: 0.9rem; background: rgba(15, 23, 42, 0.7); padding: 12px; border-radius: 6px; margin: 8px 0;">
            &bull; &delta; = &sum;<sub>i</sub> |&phi;<sub>i</sub> - &phi;'<sub>i</sub>| &nbsp;&nbsp;[L1 explanation distance]<br/>
            &bull; magnitude = (&sum;<sub>i</sub> |&phi;<sub>i</sub>| + &sum;<sub>i</sub> |&phi;'<sub>i</sub>|) / 2 &nbsp;&nbsp;[Mean L1 explanation mass]<br/>
            &bull; ERS = 1 - &delta; / (2 &times; magnitude) &nbsp;&nbsp;when magnitude &gt; 0<br/>
            &bull; ERS = 1.0 &nbsp;&nbsp;when magnitude == 0 (both vectors zero)
        </div>
        <p style="margin: 0; font-size: 0.82rem; color: {PALETTE['text_muted']};">
            Formula Version: <b>{ERS_FORMULA_VERSION}</b> &bull; Higher scores indicate greater explanation stability. Bounded strictly in [0.0, 1.0].
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Feature-Wise Test Suite Configuration
st.markdown("#### 🔬 Run Feature-Wise Robustness Suite")
c_cfg1, c_cfg2 = st.columns([2, 1])

with c_cfg1:
    selected_features = st.multiselect(
        "Select Network Flow Features for Comparative Robustness Analysis",
        options=list(X_test.columns),
        default=[f for f in SYNOPSIS_KEY_FEATURES if f in X_test.columns] or list(X_test.columns)[:4],
    )

with c_cfg2:
    n_samples_eval = st.slider("Test Records to Sample", min_value=3, max_value=25, value=10, step=1)
    n_cands_eval = st.slider("Perturbations Per Record", min_value=5, max_value=30, value=15, step=5)

if st.button("🚀 Execute Feature-Wise ERS Suite", type="primary", use_container_width=True):
    with st.spinner("Executing systematic feature perturbations and computing ERS distributions..."):
        suite_res = rob_analyzer.run_feature_wise_suite(
            X_test=X_test,
            feature_list=selected_features,
            n_samples_per_feature=n_samples_eval,
            n_candidates_per_sample=n_cands_eval,
            random_seed=42,
        )
        st.session_state.feature_analysis_results = suite_res
        st.session_state.experiment_log.append(
            f"Completed feature-wise robustness suite across {len(suite_res['feature_summaries'])} features."
        )

# Render Results
if st.session_state.feature_analysis_results is not None:
    res = st.session_state.feature_analysis_results
    summaries = res["feature_summaries"]

    st.markdown("---")
    st.markdown("### 📊 Empirical Feature-Wise Robustness Results")

    if res["unmatched_features"]:
        st.info(f"ℹ️ Unmatched features (absent from dataset): {', '.join(res['unmatched_features'])}")

    # Summary Table
    table_data = []
    for s in summaries:
        table_data.append({
            "Feature": s["feature"],
            "Preserved / Valid": f"{s['preserved']} / {s['valid']}",
            "Preservation Rate": format_rate(s['preservation_rate']),
            "Mean ERS": f"{s['mean_ers']:.4f}" if s["mean_ers"] is not None else "N/A",
            "Median ERS": f"{s['median_ers']:.4f}" if s["median_ers"] is not None else "N/A",
            "Std ERS": f"{s['std_ers']:.4f}" if s["std_ers"] is not None else "N/A",
            "IQR ERS": f"{s['iqr_ers']:.4f}" if s["iqr_ers"] is not None else "N/A",
            "Min / Max ERS": f"{s['min_ers']:.2f} / {s['max_ers']:.2f}" if s["min_ers"] is not None else "N/A",
            "Stability Interpretation": explain_ers_score_meaning(s["mean_ers"]) if s["mean_ers"] is not None else "N/A",
        })
    
    st.dataframe(pd.DataFrame(table_data), use_container_width=True)

    # Box Plot Comparison of ERS Distributions
    st.markdown("#### 📦 ERS Distribution Box Plot Across Features")
    box_records = []
    for s in summaries:
        for val in s["raw_ers_list"]:
            box_records.append({"Feature": s["feature"], "Operational ERS": val})

    if box_records:
        box_df = pd.DataFrame(box_records)
        fig_box = px.box(
            box_df,
            x="Feature",
            y="Operational ERS",
            color="Feature",
            points="all",
            title="Explanation Robustness Score Distribution Across Perturbed Features",
        )
        fig_box.update_layout(get_dark_plotly_layout("ERS Distribution Box Plot", height=420))
        st.plotly_chart(fig_box, use_container_width=True)

    # Preservation Rate Comparison
    st.markdown("#### 🎯 Prediction Preservation Rate by Feature")
    pres_df = pd.DataFrame({
        "Feature": [s["feature"] for s in summaries],
        "Preservation Rate": [rate_to_percent(s["preservation_rate"]) for s in summaries],
    })
    fig_pres = px.bar(
        pres_df,
        x="Feature",
        y="Preservation Rate",
        color="Feature",
        text_auto=".1f",
        title="Prediction Preservation Rate (%) Under Domain Perturbation",
    )
    fig_pres.update_layout(get_dark_plotly_layout("Prediction Preservation Rate", height=350), yaxis_title="Preservation Rate (%)")
    st.plotly_chart(fig_pres, use_container_width=True)
