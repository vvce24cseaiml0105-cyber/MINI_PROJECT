"""
Page 9: Statistical Analysis for XAI-IDS.
Non-parametric hypothesis testing (Mann-Whitney U, Wilcoxon Signed-Rank),
Cliff's delta effect sizes, and Holm-Bonferroni multi-test adjustments.
"""

import streamlit as st
import pandas as pd
import numpy as np

from src.ui_helpers import apply_theme, render_header, render_empty_state
from src.config import PALETTE
from src.statistics_analysis import (
    compute_cliffs_delta,
    perform_mann_whitney_u_test,
    perform_wilcoxon_signed_rank_test,
    apply_holm_bonferroni_correction,
    aggregate_by_source_record,
)

st.set_page_config(page_title="Statistical Analysis | XAI-IDS", page_icon="📐", layout="wide")
apply_theme()
render_header("Non-Parametric Statistical Testing & Effect Size Analysis")

has_feature_res = st.session_state.feature_analysis_results is not None
has_attack_res = st.session_state.attack_analysis_results is not None

if not has_feature_res and not has_attack_res:
    render_empty_state(
        step_title="Robustness Analysis Results",
        instruction="Please execute either the Feature-Wise ERS Suite (Page 7) or Attack-Wise Analysis (Page 8) before running statistical tests.",
        target_page="7_ERS_Analysis",
    )
    st.stop()

st.markdown("### 📐 Non-Parametric Hypothesis Testing")
st.markdown(
    f"""
    <div class="callout-box" style="border-left-color: {PALETTE['accent_blue']};">
        <b>Statistical Rigour Note:</b> Explanation Robustness Scores typically violate Gaussian normality assumptions. 
        We therefore apply <b>distribution-free non-parametric tests</b>:
        <ul style="margin: 0.3rem 0 0 1rem; padding: 0;">
            <li><b>Mann-Whitney U Test:</b> For comparing independent groups (e.g. FTP-Patator vs SSH-Patator or Feature A vs Feature B).</li>
            <li><b>Cliff's Delta (&delta;):</b> Quantifies non-parametric effect size without distributional assumptions.</li>
            <li><b>Wilcoxon Signed-Rank Test:</b> For matched paired observations.</li>
            <li><b>Record-Level Aggregation:</b> Mitigates pseudoreplication when multiple perturbations stem from the same network flow.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

# Test Selection
test_source = st.radio(
    "Data Source for Statistical Comparison",
    options=["Attack-Wise Results" if has_attack_res else None, "Feature-Wise Results" if has_feature_res else None],
    index=0 if has_attack_res else 1,
    horizontal=True,
)

# Populate Group Choices
group_dict = {}
raw_records = []

if test_source == "Attack-Wise Results" and has_attack_res:
    summaries = st.session_state.attack_analysis_results["attack_summaries"]
    raw_records = st.session_state.attack_analysis_results["raw_records"]
    for s in summaries:
        if s["raw_ers_list"]:
            group_dict[s["attack_category"]] = s["raw_ers_list"]

elif test_source == "Feature-Wise Results" and has_feature_res:
    summaries = st.session_state.feature_analysis_results["feature_summaries"]
    raw_records = st.session_state.feature_analysis_results["raw_records"]
    for s in summaries:
        if s["raw_ers_list"]:
            group_dict[s["feature"]] = s["raw_ers_list"]

if len(group_dict) < 2:
    _name_key = "attack_category" if test_source == "Attack-Wise Results" else "feature"
    _empty = [str(s[_name_key]).strip() for s in summaries if not s["raw_ers_list"]] if (has_attack_res or has_feature_res) else []
    _msg = "⚠️ At least two groups with valid ERS observations are required to execute statistical tests."
    if group_dict:
        _msg += f"\n\nGroups with ERS values: **{', '.join(str(k).strip() for k in group_dict)}**."
    if _empty:
        _msg += (f"\n\nGroups with **no** ERS values: **{', '.join(_empty)}**. ERS is only computed for "
                 "perturbations that keep the model's prediction unchanged, and for these groups every "
                 "perturbation flipped it.")
    if test_source == "Attack-Wise Results":
        _msg += ("\n\n**Fix:** go to **Attack Wise Analysis**, choose a different *Target Feature to Perturb* "
                 "(e.g. **Flow Duration** instead of Destination Port) and run it again.")
    st.warning(_msg)
    st.stop()

c_test1, c_test2 = st.columns(2)

with c_test1:
    group_names = list(group_dict.keys())
    g1_name = st.selectbox("Group 1 (Baseline)", options=group_names, index=0)
    g2_name = st.selectbox("Group 2 (Comparison)", options=group_names, index=1 if len(group_names) > 1 else 0)

with c_test2:
    test_type = st.selectbox(
        "Hypothesis Test Type",
        options=["Mann-Whitney U (Independent Groups)", "Wilcoxon Signed-Rank (Paired Matched)", "Cliff's Delta Only"],
    )
    alpha_level = st.selectbox("Significance Level (alpha)", options=[0.05, 0.01, 0.001], index=0)
    aggregate_records = st.checkbox("Aggregate by Source Record (Prevent Pseudoreplication)", value=True)

g1_data = group_dict[g1_name]
g2_data = group_dict[g2_name]

# If aggregation selected, aggregate by sample_idx if raw records available
if aggregate_records and raw_records:
    df_raw = pd.DataFrame(raw_records)
    if not df_raw.empty and "sample_idx" in df_raw.columns:
        if test_source == "Attack-Wise Results" and "attack_category" in df_raw.columns:
            g1_sub = df_raw[df_raw["attack_category"] == g1_name]
            g2_sub = df_raw[df_raw["attack_category"] == g2_name]
            g1_agg = aggregate_by_source_record(g1_sub.to_dict("records"))
            g2_agg = aggregate_by_source_record(g2_sub.to_dict("records"))
            if not g1_agg.empty and not g2_agg.empty:
                g1_data = list(g1_agg["mean_ers"].dropna())
                g2_data = list(g2_agg["mean_ers"].dropna())
        elif test_source == "Feature-Wise Results" and "target_feature" in df_raw.columns:
            g1_sub = df_raw[df_raw["target_feature"] == g1_name]
            g2_sub = df_raw[df_raw["target_feature"] == g2_name]
            g1_agg = aggregate_by_source_record(g1_sub.to_dict("records"))
            g2_agg = aggregate_by_source_record(g2_sub.to_dict("records"))
            if not g1_agg.empty and not g2_agg.empty:
                g1_data = list(g1_agg["mean_ers"].dropna())
                g2_data = list(g2_agg["mean_ers"].dropna())

st.markdown("<br/>", unsafe_allow_html=True)

if st.button("🧪 Execute Statistical Test", type="primary", use_container_width=True):
    with st.spinner("Computing test statistic, p-value, and effect size..."):
        test_out = None
        if "Mann-Whitney" in test_type:
            test_out = perform_mann_whitney_u_test(
                group1=g1_data,
                group2=g2_data,
                group1_name=g1_name,
                group2_name=g2_name,
                alpha=alpha_level,
            )
        elif "Wilcoxon" in test_type:
            # Match lengths if paired
            min_len = min(len(g1_data), len(g2_data))
            test_out = perform_wilcoxon_signed_rank_test(
                paired_before=g1_data[:min_len],
                paired_after=g2_data[:min_len],
                condition1_name=g1_name,
                condition2_name=g2_name,
                alpha=alpha_level,
            )
        else:
            delta_res = compute_cliffs_delta(g1_data, g2_data)
            test_out = {
                "test_name": "Cliff's Delta Effect Size",
                "is_valid": True,
                "group1_name": g1_name,
                "group2_name": g2_name,
                "n1": len(g1_data),
                "n2": len(g2_data),
                "cliffs_delta": delta_res["cliffs_delta"],
                "effect_magnitude": delta_res["magnitude"],
                "interpretation": delta_res["interpretation"],
                "limitation": "Quantifies empirical dominance magnitude; does not assess null-hypothesis rejection.",
            }

        if test_out:
            st.session_state.statistical_results.append(test_out)
            # Re-apply Holm correction to all tests recorded
            st.session_state.statistical_results = apply_holm_bonferroni_correction(
                st.session_state.statistical_results
            )
            st.session_state.experiment_log.append(
                f"Ran {test_out['test_name']} between '{g1_name}' and '{g2_name}'."
            )

# Render Test Results
if st.session_state.statistical_results:
    st.markdown("---")
    st.markdown("### 📊 Statistical Test Findings & Effect Sizes")

    for idx, t in enumerate(reversed(st.session_state.statistical_results)):
        with st.expander(f"Test #{len(st.session_state.statistical_results) - idx}: {t['test_name']} — {t.get('group1_name', t.get('condition1_name'))} vs {t.get('group2_name', t.get('condition2_name'))}", expanded=True):
            if not t.get("is_valid", False):
                st.error(f"❌ Test Invalid: {t.get('reason')}")
                continue

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.metric("Sample Sizes", f"N1={t.get('n1', t.get('n_pairs'))}, N2={t.get('n2', t.get('n_pairs'))}")
            with r2:
                stat_val = t.get("u_statistic", t.get("w_statistic", t.get("cliffs_delta")))
                st.metric("Test Statistic", f"{stat_val:.3f}" if stat_val is not None else "N/A")
            with r3:
                p_val = t.get("p_value")
                st.metric("P-Value", f"{p_val:.4e}" if p_val is not None else "N/A")
            with r4:
                adj_p = t.get("adjusted_p_value_holm")
                st.metric("Holm-Adjusted P-Value", f"{adj_p:.4e}" if adj_p is not None else "N/A")

            st.markdown(
                f"""
                <div style="background:{PALETTE['bg_card']}; border:1px solid {PALETTE['border']}; padding:12px; border-radius:6px; margin:10px 0;">
                    <b>Interpretation:</b> {t.get('interpretation')}<br/>
                    <span style="font-size:0.8rem; color:{PALETTE['text_muted']};"><b>Limitation:</b> {t.get('limitation')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("🗑️ Clear Statistical Results History"):
        st.session_state.statistical_results = []
        st.rerun()
