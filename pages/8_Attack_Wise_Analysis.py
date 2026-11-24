"""
Page 8: Attack-Wise Robustness Analysis for XAI-IDS.
Compares explanation stability across specific intrusion families (FTP-Patator vs SSH-Patator vs Benign).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, render_empty_state, get_dark_plotly_layout
from src.config import PALETTE, SYNOPSIS_KEY_ATTACKS, SYNOPSIS_KEY_FEATURES
from src.validation import find_matching_feature, format_rate, rate_to_percent
from src.attack_analysis import RobustnessAnalyzer
from src.ers import explain_ers_score_meaning

st.set_page_config(page_title="Attack-Wise Analysis | XAI-IDS", page_icon="⚔️", layout="wide")
apply_theme()
render_header("Attack-Wise Explanation Robustness Analysis (FTP-Patator vs SSH-Patator)")

if st.session_state.model_trainer is None or st.session_state.shap_manager is None:
    render_empty_state(
        step_title="Model & SHAP Initialization",
        instruction="Please train the model before running attack-wise comparative robustness experiments.",
        target_page="3_Model_Training",
    )
    st.stop()

split_data = st.session_state.processed_data
X_test = split_data["X_test"]
y_raw_test = split_data["y_raw_test"]
pert_exp = st.session_state.perturbation_experiment

if st.session_state.robustness_analyzer is None:
    rob_analyzer = RobustnessAnalyzer(pert_exp)
    st.session_state.robustness_analyzer = rob_analyzer
else:
    rob_analyzer = st.session_state.robustness_analyzer

st.markdown("### ⚔️ Comparative Analysis Across Intrusion Categories")

st.markdown(
    f"""
    <div class="callout-box" style="border-left-color: {PALETTE['accent_cyan']};">
        <b>💡 Methodological Distinction:</b> The trained XGBoost model operates as a binary classifier (0=Benign, 1=Attack). 
        To evaluate whether explanations for specific attack archetypes exhibit differing fragility, 
        we track each test sample's original multiclass label (such as <b>FTP-Patator</b> and <b>SSH-Patator</b>) 
        and measure explanation stability under targeted perturbations.
    </div>
    """,
    unsafe_allow_html=True,
)

# Configuration
c_atk1, c_atk2 = st.columns(2)

with c_atk1:
    available_attacks = list(y_raw_test.unique())
    # Pre-select synopsis key attacks if available
    default_selected = [a for a in SYNOPSIS_KEY_ATTACKS if a in available_attacks]
    if "BENIGN" in available_attacks:
        default_selected.append("BENIGN")

    selected_attacks = st.multiselect(
        "Attack Categories to Compare",
        options=available_attacks,
        default=default_selected if default_selected else available_attacks[:2],
        help="Select intrusion categories to evaluate under identical perturbation constraints.",
    )

with c_atk2:
    available_cols = list(X_test.columns)
    # Default to Flow Duration: perturbing Destination Port moves FTP/SSH flows off ports 21/22,
    # which flips every attack prediction to BENIGN, so no attack sample yields an ERS value.
    default_feat = (find_matching_feature("Flow Duration", available_cols)
                    or find_matching_feature("Destination Port", available_cols) or available_cols[0])
    target_feature = st.selectbox(
        "Target Feature to Perturb",
        options=available_cols,
        index=available_cols.index(default_feat) if default_feat in available_cols else 0,
        help="ERS is only computed for perturbations that keep the model's prediction unchanged. "
             "Port features flip FTP/SSH-Patator predictions, so they usually yield no attack ERS values.",
    )
    max_samples = st.slider("Max Samples Per Category", min_value=3, max_value=25, value=10, step=1)

if st.button("🚀 Execute Attack-Wise Robustness Comparison", type="primary", use_container_width=True):
    with st.spinner("Running perturbation experiments across attack categories..."):
        atk_results = rob_analyzer.run_attack_wise_suite(
            X_test=X_test,
            y_raw_test=y_raw_test,
            target_feature=target_feature,
            target_attacks=selected_attacks,
            max_samples_per_attack=max_samples,
            n_candidates=15,
            random_seed=42,
        )
        st.session_state.attack_analysis_results = atk_results
        st.session_state.experiment_log.append(
            f"Executed attack-wise analysis for '{target_feature}' across {len(selected_attacks)} categories."
        )

# Render Attack Analysis Outcomes
if st.session_state.attack_analysis_results is not None:
    res = st.session_state.attack_analysis_results
    summaries = res["attack_summaries"]

    st.markdown("---")
    st.markdown("### 📊 Attack-Wise Robustness Results")

    if res["unavailable_attacks"]:
        for un in res["unavailable_attacks"]:
            st.warning(f"⚠️ Category '{un['attack_name']}' is absent from the held-out test partition.")

    for s in summaries:
        if s["qualifying_ers_count"] == 0 and s["valid"] > 0:
            st.warning(
                f"⚠️ **{s['attack_category']}**: 0 of {s['valid']} perturbations of "
                f"'{str(s['target_feature']).strip()}' kept the model's prediction, so no ERS values were "
                "produced. The model relies on this feature to detect this class (itself a finding). "
                "To get ERS values for statistical testing, choose another feature, e.g. Flow Duration."
            )

    # Results Table
    table_rows = []
    for s in summaries:
        table_rows.append({
            "Intrusion Category": s["attack_category"],
            "Available in Test": s["total_available_in_test"],
            "Evaluated Samples": s["evaluated_samples"],
            "Preserved / Valid": f"{s['preserved']} / {s['valid']}",
            "Preservation Rate": format_rate(s['preservation_rate']),
            "Mean ERS": f"{s['mean_ers']:.4f}" if s["mean_ers"] is not None else "N/A",
            "Median ERS": f"{s['median_ers']:.4f}" if s["median_ers"] is not None else "N/A",
            "Std ERS": f"{s['std_ers']:.4f}" if s["std_ers"] is not None else "N/A",
            "Interpretation": explain_ers_score_meaning(s["mean_ers"]) if s["mean_ers"] is not None else "N/A",
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    # Box Plot Comparing Attack ERS
    box_records = []
    for s in summaries:
        for val in s["raw_ers_list"]:
            box_records.append({"Attack Category": s["attack_category"], "Operational ERS": val})

    if box_records:
        box_df = pd.DataFrame(box_records)
        c_p1, c_p2 = st.columns(2)

        with c_p1:
            fig_box = px.box(
                box_df,
                x="Attack Category",
                y="Operational ERS",
                color="Attack Category",
                points="all",
                color_discrete_sequence=[PALETTE["accent_cyan"], PALETTE["danger"], PALETTE["accent_blue"]],
                title=f"ERS Stability Across Attack Categories (Target: {res['target_feature']})",
            )
            fig_box.update_layout(get_dark_plotly_layout("ERS Distribution by Attack", height=380))
            st.plotly_chart(fig_box, use_container_width=True)

        with c_p2:
            pres_df = pd.DataFrame({
                "Attack Category": [s["attack_category"] for s in summaries],
                "Preservation Rate": [rate_to_percent(s["preservation_rate"]) for s in summaries],
            })
            fig_bar = px.bar(
                pres_df,
                x="Attack Category",
                y="Preservation Rate",
                color="Attack Category",
                text_auto=".1f",
                color_discrete_sequence=[PALETTE["accent_cyan"], PALETTE["danger"], PALETTE["accent_blue"]],
                title=f"Prediction Preservation Rate (%) by Attack Family",
            )
            fig_bar.update_layout(get_dark_plotly_layout("Preservation Rate by Attack", height=380), yaxis_title="Preservation Rate (%)")
            st.plotly_chart(fig_bar, use_container_width=True)
