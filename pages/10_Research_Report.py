"""
Page 10: Research Report Generation & Export for XAI-IDS.
Compiles complete academic experiment reports in PDF, JSON, and CSV formats.
"""

import streamlit as st
import pandas as pd
import json
import time

from src.ui_helpers import apply_theme, render_header, render_empty_state
from src.config import PALETTE, ERS_FORMULA_VERSION, ERS_DEFINITION_TITLE, REPORTS_DIR, BASE_DIR
from src.validation import format_rate
from src.report_generator import (
    generate_pdf_report,
    export_experiment_json,
    export_perturbations_csv,
)

st.set_page_config(page_title="Research Report | XAI-IDS", page_icon="📄", layout="wide")
apply_theme()
render_header("Comprehensive Academic Research Report Generation")

st.markdown("### 📄 Experiment Report & Artifact Export")

# Compile current experiment state
experiment_state = {
    "project_title": "Evaluating Explanation Robustness of XGBoost-Based Network Intrusion Detection Under Prediction-Preserving Feature Perturbations",
    "project_short_name": "XAI-IDS",
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "ers_formula_version": ERS_FORMULA_VERSION,
    "ers_metric_title": ERS_DEFINITION_TITLE,
    "random_seed": 42,
    "dataset_metadata": st.session_state.dataset_meta or {},
    "preprocessing_summary": st.session_state.preprocessing_summary or {},
    "model_metadata": st.session_state.model_trainer.train_metadata_ if st.session_state.model_trainer else {},
    "evaluation_metrics": st.session_state.evaluation_metrics or {},
    "feature_analysis": st.session_state.feature_analysis_results or {},
    "attack_analysis": st.session_state.attack_analysis_results or {},
    "statistical_analysis": st.session_state.statistical_results or [],
    "audit_log": st.session_state.experiment_log or [],
}

c_exp1, c_exp2, c_exp3 = st.columns(3)

# 1. PDF Download
with c_exp1:
    st.markdown(
        f"""
        <div class="xai-card" style="text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">📑</div>
            <h4 style="color: {PALETTE['accent_cyan']}; margin: 0 0 0.5rem 0;">Academic PDF Report</h4>
            <p style="font-size: 0.82rem; color: {PALETTE['text_secondary']};">
                Formal research report with executive summary, tables, ERS equations, and findings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        pdf_bytes = generate_pdf_report(experiment_state)
        st.download_button(
            "⬇️ Download PDF Research Report",
            data=pdf_bytes,
            file_name="XAI_IDS_Academic_Report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    except Exception as e:
        st.error(f"PDF compilation error: {str(e)}")

# 2. JSON Archive Download
with c_exp2:
    st.markdown(
        f"""
        <div class="xai-card" style="text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">💾</div>
            <h4 style="color: {PALETTE['accent_blue']}; margin: 0 0 0.5rem 0;">JSON Experiment Archive</h4>
            <p style="font-size: 0.82rem; color: {PALETTE['text_secondary']};">
                Complete machine-readable audit trail of model parameters, metrics, and seeds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    json_text = export_experiment_json(experiment_state)
    st.download_button(
        "⬇️ Download JSON Archive",
        data=json_text.encode("utf-8"),
        file_name="xai_ids_experiment_archive.json",
        mime="application/json",
        width="stretch",
    )

# 3. CSV Raw Data Download
with c_exp3:
    st.markdown(
        f"""
        <div class="xai-card" style="text-align: center;">
            <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">📊</div>
            <h4 style="color: {PALETTE['success']}; margin: 0 0 0.5rem 0;">Perturbations CSV Log</h4>
            <p style="font-size: 0.82rem; color: {PALETTE['text_secondary']};">
                Raw candidate perturbations, prediction-preservation status, delta, and ERS values.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    raw_recs = []
    if st.session_state.feature_analysis_results:
        raw_recs.extend(st.session_state.feature_analysis_results.get("raw_records", []))
    if st.session_state.attack_analysis_results:
        raw_recs.extend(st.session_state.attack_analysis_results.get("raw_records", []))
    
    csv_text = export_perturbations_csv(raw_recs)
    st.download_button(
        "⬇️ Download Raw Perturbations (CSV)",
        data=csv_text.encode("utf-8"),
        file_name="xai_ids_perturbation_log.csv",
        mime="text/csv",
        width="stretch",
    )

# Live Preview of Research Report Sections
st.markdown("---")
st.markdown("### 📋 Executive Report Preview")

tab_p1, tab_p2, tab_p3 = st.tabs(["1. Abstract & Objectives", "2. Empirical Outcomes", "3. Methodology & SDG Alignment"])

with tab_p1:
    st.markdown(
        f"""
        #### Project Abstract & Motivation
        - **Title:** {experiment_state['project_title']}
        - **Target Intrusion Detection Domain:** Network Intrusion Detection System (NIDS) using XGBoost binary classification.
        - **Core Hypothesis:** Machine learning models for intrusion detection can yield high test set classification performance (Accuracy > 95%), yet their internal feature explanations (SHAP attributions) may exhibit significant volatility under realistic, prediction-preserving feature mutations.
        - **Key Objective:** Quantify explanation stability using an operational **Explanation Robustness Score (ERS)** under domain-constrained perturbations of flow characteristics such as Destination Port and TCP flag counts.
        """
    )

with tab_p2:
    st.markdown("#### Summary of Empirical Measurements")
    eval_m = experiment_state["evaluation_metrics"]
    if eval_m:
        st.write(f"- **Test Classification Accuracy:** {eval_m.get('accuracy', 0):.4f}")
        st.write(f"- **Test Detection Rate (Recall):** {eval_m.get('recall', 0):.4f}")
        st.write(f"- **Test F1-Score:** {eval_m.get('f1_score', 0):.4f}")
        st.write(f"- **False Alarm Rate (FPR):** {eval_m.get('false_positive_rate', 0):.4f}")
    else:
        st.info("Model evaluation has not yet been executed in this session.")

    f_sums = experiment_state["feature_analysis"].get("feature_summaries", [])
    if f_sums:
        st.markdown("##### Feature Robustness Summary Table")
        st.table(pd.DataFrame([
            {
                "Feature": f["feature"],
                "Preservation Rate": format_rate(f['preservation_rate']),
                "Mean ERS": f"{f['mean_ers']:.4f}" if f['mean_ers'] is not None else "N/A",
                "Median ERS": f"{f['median_ers']:.4f}" if f['median_ers'] is not None else "N/A",
            }
            for f in f_sums
        ]))
    else:
        st.info("Feature-wise robustness experiments not yet executed.")

with tab_p3:
    st.markdown(
        f"""
        #### Operational Definitions, Limitations & SDG Alignment
        - **ERS Mathematical Definition:**
          `ERS = 1 - (delta / (2 * magnitude))` where `delta` is the L1 explanation distance between baseline and perturbed SHAP vectors, and `magnitude` is their mean L1 norm.
        - **Academic Limitations:**
          1. ERS is an operational stability metric, not a verification of physical ground-truth causality.
          2. Perturbations are evaluated against a fixed trained model.
        - **Sustainable Development Goals Alignment:**
          - **SDG 9 (Industry, Innovation & Infrastructure):** Enhances resilient cyber-defense infrastructure.
          - **SDG 16 (Peace, Justice & Strong Institutions):** Provides accountable and verifiable AI explanations.
        """
    )

# Offline study results (E1-E4, produced by experiments/ scripts, not by this session)
st.markdown("---")
st.markdown("### 🧪 Study Results: Dependency Checks and Confidence Tolerances (E1–E4)")
st.caption(
    "These results come from the offline experiment runs on the real CICIDS2017 CSVs (reports/phase7, "
    "reports/phase8), not from the interactive session above. Values are the mean over seeds, with "
    "[min, max] over seeds in brackets. Per-seed 95% cluster-bootstrap CIs are in each run's summary "
    "folder, and run-level charts are on the Robustness Profiles page."
)

TABLES_DIR = REPORTS_DIR / "paper_tables"
MANUSCRIPT = BASE_DIR / "docs" / "manuscript.md"
TABLE_INFO = {
    "T2_dependency": ("Dependency effect: E2 − E1", "Coupled perturbation with enhanced checks minus "
                      "single-feature perturbation with basic checks, on matched (record, feature) cells and "
                      "after adjusting for input-change size."),
    "T3_confidence": ("Confidence filter effect: E3 − E1, E4 − E2", "Change from adding a confidence "
                      "tolerance, at each tolerance, on matched cells."),
    "T1_conditions": ("Conditions", "Mean similarity and the share of cells with at least one eligible "
                      "candidate, per condition."),
    "T4_runs": ("Runs", "Records, candidates, split and held-out accuracy for every seed run."),
}

if not TABLES_DIR.exists():
    st.info("No study tables found. Build them with `python -m experiments.build_results_tables` "
            "(see README, Research extension).")
else:
    present = [k for k in TABLE_INFO if (TABLES_DIR / f"{k}.csv").exists()]
    if present:
        tabs = st.tabs([TABLE_INFO[k][0] for k in present])
        for tab, key in zip(tabs, present):
            with tab:
                df = pd.read_csv(TABLES_DIR / f"{key}.csv")
                st.caption(TABLE_INFO[key][1])
                if "Setting" in df.columns and df["Setting"].nunique() > 1:
                    pick = st.multiselect("Settings", list(df["Setting"].unique()),
                                          default=list(df["Setting"].unique()), key=f"set_{key}")
                    df = df[df["Setting"].isin(pick)]
                st.dataframe(df, hide_index=True, width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        if (TABLES_DIR / "tables.md").exists():
            st.download_button("⬇️ Download headline tables (Markdown)",
                               data=(TABLES_DIR / "tables.md").read_bytes(),
                               file_name="xai_ids_headline_tables.md", mime="text/markdown", width="stretch")
    with d2:
        if MANUSCRIPT.exists():
            st.download_button("⬇️ Download manuscript draft (Markdown)", data=MANUSCRIPT.read_bytes(),
                               file_name="xai_ids_manuscript.md", mime="text/markdown", width="stretch")
