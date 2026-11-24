"""
Page 2: Data Preprocessing Pipeline & Stratified Splitting for XAI-IDS.
Implements cleaning, duplicate column removal, leakage avoidance, and binary target conversion.
"""

import streamlit as st
import pandas as pd
import numpy as np

from src.ui_helpers import apply_theme, render_header, render_empty_state
from src.config import PALETTE, DEFAULT_TEST_SIZE, DEFAULT_RANDOM_SEED
from src.preprocessing import PreprocessingPipeline, find_label_column
from src.validation import normalize_column_name

st.set_page_config(page_title="Data Preprocessing | XAI-IDS", page_icon="⚙️", layout="wide")
apply_theme()
render_header("Data Preprocessing & Leakage-Free Train/Test Partitioning")

if st.session_state.raw_df is None:
    render_empty_state(
        step_title="Dataset Ingestion",
        instruction="Please load or upload a CICIDS2017 dataset in the Dataset Explorer before configuring the preprocessing pipeline.",
        target_page="1_Dataset_Explorer",
    )
    st.stop()

raw_df = st.session_state.raw_df
st.markdown("### ⚙️ Preprocessing Pipeline Configuration")

# Detected Label Column
detected_label = find_label_column(list(raw_df.columns))

c_conf1, c_conf2 = st.columns(2)

with c_conf1:
    st.markdown("#### 🧹 Data Quality & Filtering Policies")
    dup_row_policy = st.selectbox(
        "Duplicate Records Policy",
        options=["drop", "keep"],
        format_func=lambda x: "Drop Duplicate Rows (Recommended for generalisation)" if x == "drop" else "Retain Duplicate Rows (Preserve empirical frequency)",
        help="Whether identical network flow rows should be deduplicated.",
    )

    remove_dup_cols = st.checkbox(
        "Remove Duplicate Feature Columns",
        value=True,
        help="Identifies and removes duplicate columns (e.g., 'Fwd Header Length.1' in CICIDS2017).",
    )

    remove_leakage = st.checkbox(
        "Remove Potential Leakage Identifiers (IPs, Timestamps, Flow IDs)",
        value=True,
        help="Prevents the classifier from memorising flow timestamps or IP addresses instead of learning packet mechanics.",
    )

    missing_strategy = st.selectbox(
        "Missing & Infinite Value Strategy",
        options=["median", "mean", "zero", "drop_rows"],
        format_func=lambda x: {
            "median": "Impute with Feature Median (Robust to outliers)",
            "mean": "Impute with Feature Mean",
            "zero": "Impute with Constant Zero",
            "drop_rows": "Drop Rows Containing NaN / Inf",
        }[x],
    )

with c_conf2:
    st.markdown("#### ✂️ Train / Test Split & Target Mapping")
    selected_label_col = st.selectbox(
        "Target Label Column",
        options=list(raw_df.columns),
        index=list(raw_df.columns).index(detected_label) if detected_label in raw_df.columns else 0,
    )

    test_ratio = st.slider("Held-Out Test Set Ratio", min_value=0.10, max_value=0.40, value=DEFAULT_TEST_SIZE, step=0.05)
    split_seed = st.number_input("Reproducibility Random Seed", value=DEFAULT_RANDOM_SEED, step=1)

# Inspect Unrecognized Labels
raw_labels = raw_df[selected_label_col].astype(str).str.strip().unique()
benign_variants = {"benign", "normal", "0"}
recognized_attacks = {"ftp-patator", "ssh-patator", "dos hulk", "portscan", "ddos", "bot", "web attack"}

unrecognized = [
    l for l in raw_labels
    if l.lower() not in benign_variants and not any(a in l.lower() for a in recognized_attacks)
]

if unrecognized:
    st.warning(
        f"⚠️ Unrecognised label names detected: {unrecognized}. "
        "By default, non-benign network flows are classified as Attack (1)."
    )

st.markdown("<br/>", unsafe_allow_html=True)

if st.button("🚀 Execute Preprocessing & Partitioning Pipeline", type="primary", use_container_width=True):
    with st.spinner("Executing pipeline: normalising names, handling infinities, splitting without leakage..."):
        pipeline = PreprocessingPipeline(
            duplicate_row_policy=dup_row_policy,
            remove_duplicate_cols=remove_dup_cols,
            remove_leakage_cols=remove_leakage,
            missing_strategy=missing_strategy,
            test_size=test_ratio,
            random_seed=split_seed,
        )

        # Leakage-free: duplicate-column detection and imputation are fitted on the training split only
        split_data, summary = pipeline.fit_transform_split(raw_df, label_col=selected_label_col)

        st.session_state.preprocessor = pipeline
        st.session_state.processed_data = split_data
        st.session_state.preprocessing_summary = summary
        
        # Reset downstream trained models and explanations on new preprocessing
        st.session_state.model_trainer = None
        st.session_state.evaluation_metrics = None
        st.session_state.shap_manager = None
        st.session_state.perturbation_experiment = None
        st.session_state.feature_analysis_results = None
        st.session_state.attack_analysis_results = None

        st.session_state.experiment_log.append(
            f"Preprocessed dataset: {summary['final_rows']} rows, {summary['final_features']} features. "
            f"Train={split_data['n_train']}, Test={split_data['n_test']}."
        )

    st.success("✅ Preprocessing complete! Train and test sets partitioned without leakage.")
    st.rerun()

# Display Preprocessing Summary if completed
if st.session_state.preprocessing_summary is not None:
    st.markdown("---")
    st.markdown("### 📊 Preprocessing Summary & Data Audit")

    summary = st.session_state.preprocessing_summary
    split_info = st.session_state.processed_data

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Initial Rows &rarr; Final Rows", f"{summary['initial_rows']:,} &rarr; {summary['final_rows']:,}")
    with col_m2:
        st.metric("Features Retained", f"{summary['final_features']} features")
    with col_m3:
        st.metric("Duplicate Rows Filtered", f"{summary['duplicate_rows_detected']:,}")
    with col_m4:
        st.metric("Duplicate Cols Dropped", f"{len(summary['duplicate_columns_removed'])}")

    # Details table
    st.markdown("#### 📋 Detailed Transformation Audit Log")
    audit_df = pd.DataFrame([
        {"Step": "Label Column Resolved", "Outcome": str(summary["label_column"])},
        {"Step": "Duplicate Row Policy", "Outcome": f"{summary['duplicate_rows_policy']} ({summary['duplicate_rows_detected']} found)"},
        {"Step": "Duplicate Feature Columns Dropped", "Outcome": ", ".join(summary["duplicate_columns_removed"]) if summary["duplicate_columns_removed"] else "None"},
        {"Step": "Potential Leakage Columns Removed", "Outcome": ", ".join(summary["leakage_columns_removed"]) if summary["leakage_columns_removed"] else "None"},
        {"Step": "Missing & Inf Strategy", "Outcome": str(summary["missing_handling_strategy"]) + (f" (fitted on {summary['fitted_on']})" if summary.get("fitted_on") else "")},
        {"Step": "Training Set Size", "Outcome": f"{split_info['n_train']} records ({(1 - split_info['test_size'])*100:.0f}%)"},
        {"Step": "Test Set Size", "Outcome": f"{split_info['n_test']} records ({split_info['test_size']*100:.0f}%)"},
        {"Step": "Stratified Splitting Applied", "Outcome": "Yes (Class proportions strictly preserved)" if split_info["stratified"] else "No"},
    ])
    st.table(audit_df)

    # Class distribution preview
    c_dist1, c_dist2 = st.columns(2)
    with c_dist1:
        st.markdown("##### Binary Target Distribution (0=Benign, 1=Attack)")
        b_df = pd.DataFrame(list(summary["class_distribution_binary"].items()), columns=["Target Class", "Count"])
        st.dataframe(b_df, use_container_width=True)

    with c_dist2:
        st.markdown("##### Original Multi-Class Intrusion Categories Preserved")
        r_df = pd.DataFrame(list(summary["raw_attack_distribution"].items()), columns=["Attack Category", "Count"])
        st.dataframe(r_df, use_container_width=True)

    # Download Cleaned Features
    st.markdown("#### 💾 Export Cleaned Dataset")
    cleaned_all = pd.concat([split_info["X_train"], split_info["X_test"]], ignore_index=True)
    cleaned_all["TARGET_LABEL"] = pd.concat([split_info["y_train"], split_info["y_test"]], ignore_index=True)
    cleaned_all["RAW_ATTACK_TYPE"] = pd.concat([split_info["y_raw_train"], split_info["y_raw_test"]], ignore_index=True)
    
    csv_bytes = cleaned_all.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Cleaned Preprocessed Dataset (CSV)",
        data=csv_bytes,
        file_name="cicids2017_cleaned_xai.csv",
        mime="text/csv",
    )
