"""
Page 1: Dataset Explorer for CICIDS2017 in XAI-IDS.
Allows uploading raw CSVs, inspecting schemas, detecting duplicates, and running diagnostics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, get_dark_plotly_layout
from src.config import PALETTE
from src.data_loader import (
    load_dataset,
    compute_dataset_diagnostics,
    generate_benchmark_cicids2017_dataset,
)
from src.preprocessing import find_label_column

st.set_page_config(page_title="Dataset Explorer | XAI-IDS", page_icon="📁", layout="wide")
apply_theme()

# Make sure the session keys this page writes exist, even when the page is opened directly
# or the server still has an older src.ui_helpers loaded.
for _key, _default in (("raw_df", None), ("dataset_meta", None), ("experiment_log", [])):
    if _key not in st.session_state:
        st.session_state[_key] = _default
render_header("Dataset Explorer & CICIDS2017 Schema Diagnostics")

st.markdown("### 📁 Dataset Ingestion & Pre-Ingestion Analysis")

# Ingestion Options Tab
tabs = st.tabs(["📤 Upload Custom CICIDS2017 CSV", "🧪 Load Synthetic Demo Dataset",
                "💽 Load from Local Folder (large files)"])

with tabs[0]:
    st.markdown(
        """
        Upload one or more official **CICIDS2017** CSV files (e.g. `Tuesday-WorkingHours.pcap_ISCX.csv` 
        containing **FTP-Patator** and **SSH-Patator** records, or `Wednesday-workingHours.pcap_ISCX.csv`).
        """
    )
    uploaded_files = st.file_uploader(
        "Select CICIDS2017 CSV File(s)",
        type=["csv", "gz", "zip", "parquet"],
        accept_multiple_files=True,
        help="CSV, compressed CSV (.csv.gz / .zip) or Parquet. Files are streamed in chunks "
             "with float32 columns, so large captures load without running out of memory.",
    )

    col_u1, col_u2 = st.columns(2)
    with col_u1:
        enable_sampling = st.checkbox("Enable Safe Sampling for Large Datasets (>100k rows)", value=True)
        sample_limit = st.number_input("Max Rows to Load", min_value=500, max_value=200000, value=10000, step=1000)
    with col_u2:
        sampling_seed = st.number_input("Sampling Random Seed", value=42, step=1)

    if uploaded_files:
        if st.button("📥 Ingest and Inspect Uploaded File(s)", type="primary"):
            try:
                with st.spinner("Reading and parsing CSV data..."):
                    dfs = []
                    filenames = []
                    total_bytes = 0

                    for uf in uploaded_files:
                        filenames.append(uf.name)
                        total_bytes += uf.size
                        df_part, _ = load_dataset(
                            uf,
                            filename=uf.name,
                            sample_size=sample_limit if enable_sampling else None,
                            random_seed=sampling_seed,
                        )
                        dfs.append(df_part)

                    # Validate schemas before concatenating
                    base_cols = list(dfs[0].columns)
                    for idx, df_i in enumerate(dfs[1:], start=1):
                        if list(df_i.columns) != base_cols:
                            st.error(
                                f"Schema mismatch detected between '{filenames[0]}' and '{filenames[idx]}'. "
                                "Cannot safely combine disparate schemas."
                            )
                            st.stop()

                    combined_df = pd.concat(dfs, ignore_index=True)
                    st.session_state.raw_df = combined_df
                    st.session_state.dataset_meta = {
                        "filename": ", ".join(filenames),
                        "file_size_bytes": total_bytes,
                        "file_size_mb": round(total_bytes / (1024 * 1024), 2),
                        "total_rows_in_file": len(combined_df),
                        "loaded_rows": len(combined_df),
                        "total_columns": len(combined_df.columns),
                        "is_sampled": enable_sampling,
                        "sample_size": sample_limit if enable_sampling else None,
                        "random_seed": sampling_seed,
                    }
                    st.session_state.experiment_log.append(
                        f"Ingested {len(uploaded_files)} file(s): {len(combined_df)} rows loaded."
                    )
                    st.success(f"✅ Successfully ingested {len(combined_df):,} records across {len(combined_df.columns)} columns!")
                    st.rerun()

            except Exception as e:
                st.error(f"❌ Error during dataset ingestion: {str(e)}")

with tabs[2]:
    import glob as _glob
    import os as _os

    st.markdown(
        """
        **Recommended for big CICIDS2017 files (100 MB+).** Reads the files straight from disk in
        chunks — no browser upload, so nothing has to be buffered in memory first.
        """
    )
    local_dir = st.text_input("Folder containing the CSV / .csv.gz / .parquet files", value="D:\\")
    found = sorted(
        f for ext in ("*.csv", "*.csv.gz", "*.zip", "*.parquet")
        for f in _glob.glob(_os.path.join(local_dir, ext))
    ) if local_dir and _os.path.isdir(local_dir) else []
    if local_dir and not found:
        st.info("No CSV / Parquet files found in that folder.")
    picked = st.multiselect(
        "Files to load", found, format_func=_os.path.basename,
        default=[f for f in found if "Tuesday" in _os.path.basename(f)][:1],
    )
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        local_sampling = st.checkbox("Sample rows (recommended)", value=True, key="local_sampling")
    with col_l2:
        local_limit = st.number_input("Max rows per file", min_value=500, max_value=3_000_000,
                                      value=50000, step=5000, key="local_limit")

    if picked and st.button("📂 Load Selected Files", type="primary"):
        try:
            with st.spinner("Streaming files from disk..."):
                dfs, metas = [], []
                for f in picked:
                    d, m = load_dataset(f, filename=_os.path.basename(f),
                                        sample_size=local_limit if local_sampling else None,
                                        random_seed=42)
                    dfs.append(d)
                    metas.append(m)
                base_cols = list(dfs[0].columns)
                for f, d in zip(picked[1:], dfs[1:]):
                    if list(d.columns) != base_cols:
                        st.error(f"Schema mismatch between '{_os.path.basename(picked[0])}' and "
                                 f"'{_os.path.basename(f)}'. Cannot safely combine them.")
                        st.stop()
                combined_df = pd.concat(dfs, ignore_index=True)
                total_bytes = sum(m["file_size_bytes"] for m in metas)
                st.session_state.raw_df = combined_df
                st.session_state.dataset_meta = {
                    "filename": ", ".join(_os.path.basename(f) for f in picked),
                    "file_size_bytes": total_bytes,
                    "file_size_mb": round(total_bytes / (1024 * 1024), 2),
                    "total_rows_in_file": sum(m["total_rows_in_file"] for m in metas),
                    "loaded_rows": len(combined_df),
                    "total_columns": len(combined_df.columns),
                    "is_sampled": any(m["is_sampled"] for m in metas),
                    "sample_size": local_limit if local_sampling else None,
                    "random_seed": 42,
                }
                st.session_state.experiment_log.append(
                    f"Loaded {len(picked)} local file(s): {len(combined_df)} rows."
                )
            st.rerun()
        except Exception as e:
            st.error(f"❌ Error during dataset ingestion: {str(e)}")

with tabs[1]:
    st.markdown(
        """
        **Synthetic demo data — for interface testing only.** Generates randomly sampled flows
        that follow the CICIDS2017 column schema. These are **not** captured network traffic and
        **not** CICIDS2017 records; do not report metrics computed on them as dataset results.
        - **Generated classes:** BENIGN (60%), FTP-Patator (20%), SSH-Patator (20%).
        - **Columns:** CICIDS2017 column names, including intentional duplicate columns.
        """
    )
    col_b1, col_b2 = st.columns([2, 1])
    with col_b1:
        bench_size = st.slider("Synthetic Sample Count", min_value=500, max_value=5000, value=1500, step=250)
    with col_b2:
        if st.button("⚡ Generate Synthetic Demo Data", use_container_width=True):
            with st.spinner("Generating synthetic demo data..."):
                bench_df = generate_benchmark_cicids2017_dataset(n_samples=bench_size, random_seed=42)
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
                st.session_state.experiment_log.append(f"Loaded SYNTHETIC demo data ({bench_size} samples, not CICIDS2017).")
                st.success("✅ Synthetic demo data loaded (interface testing only). You can now explore the schema diagnostics below.")
                st.rerun()

st.markdown("---")

# Display Active Dataset Diagnostics if loaded
if st.session_state.raw_df is None:
    st.info("ℹ️ No active dataset is currently loaded. Please upload a CICIDS2017 CSV file, or generate synthetic demo data for interface testing.")
else:
    df = st.session_state.raw_df
    meta = st.session_state.dataset_meta

    st.markdown("### 🔍 Dataset Diagnostics & Schema Quality")

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Rows", f"{len(df):,}")
    with m2:
        st.metric("Total Columns", f"{len(df.columns)}")
    with m3:
        st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB")
    with m4:
        st.metric("Sampling Active", "Yes" if meta.get("is_sampled") else "No")

    # Diagnostics inspection
    with st.spinner("Computing rigorous data quality diagnostics..."):
        diag = compute_dataset_diagnostics(df)

    # Collapse the pairwise matches into groups of identical columns (A == B, B == C -> {A, B, C}),
    # and separate columns that are identical only because they are constant (e.g. all zeros).
    _parent = {}

    def _find(c):
        _parent.setdefault(c, c)
        while _parent[c] != c:
            _parent[c] = _parent[_parent[c]]
            c = _parent[c]
        return c

    for _c1, _c2 in diag["duplicate_feature_pairs"]:
        _parent[_find(_c2)] = _find(_c1)
    _groups = {}
    for _c in _parent:
        _groups.setdefault(_find(_c), []).append(_c)
    _order = {c: i for i, c in enumerate(df.columns)}
    constant_cols, dup_groups = [], []
    for _g in _groups.values():
        _g = sorted(_g, key=_order.get)
        if df[_g[0]].nunique(dropna=False) <= 1:
            constant_cols.extend(_g)
        else:
            dup_groups.append(_g)
    redundant_count = len(constant_cols) + sum(len(g) - 1 for g in dup_groups)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Duplicate Rows", f"{diag['duplicate_rows']:,}")
    with d2:
        st.metric("Redundant Feature Columns", f"{redundant_count}",
                  help=f"{len(diag['duplicate_feature_pairs'])} identical column pairs, collapsed into "
                       f"{len(dup_groups)} duplicate groups + {len(constant_cols)} constant columns.")
    with d3:
        st.metric("Missing Cell Count", f"{diag['total_missing_values']:,}")
    with d4:
        st.metric("Infinite Cell Count", f"{diag['total_inf_values']:,}")

    if redundant_count:
        st.info(
            f"ℹ️ **{redundant_count} redundant feature columns found** "
            f"({len(dup_groups)} groups of identical columns, {len(constant_cols)} constant columns). "
            "This is normal for CICIDS2017 — they are removed automatically in the Preprocessing step."
        )
        with st.expander("Show redundant columns"):
            if dup_groups:
                st.markdown("**Identical columns** (the first one in each group is kept):")
                st.markdown("\n".join(
                    f"- **{g[0].strip()}** = " + " = ".join(c.strip() for c in g[1:]) for g in dup_groups
                ))
            if constant_cols:
                st.markdown("**Constant columns** (same value in every row, carry no information):")
                st.markdown(", ".join(c.strip() for c in constant_cols))

    # Class Label Distribution
    label_col = find_label_column(list(df.columns))
    st.markdown("#### 🎯 Ground-Truth Label Distribution")

    if label_col:
        col_c1, col_c2 = st.columns([1, 1])
        with col_c1:
            lbl_counts = df[label_col].value_counts().reset_index()
            lbl_counts.columns = ["Class Category", "Flow Count"]
            lbl_counts["Percentage"] = (lbl_counts["Flow Count"] / len(df) * 100).round(2).astype(str) + "%"
            st.dataframe(lbl_counts, use_container_width=True)

        with col_c2:
            fig = px.bar(
                lbl_counts,
                x="Class Category",
                y="Flow Count",
                color="Class Category",
                color_discrete_sequence=[PALETTE["accent_cyan"], PALETTE["danger"], PALETTE["accent_blue"], PALETTE["warning"]],
                title="CICIDS2017 Network Flow Class Breakdown",
            )
            fig.update_layout(get_dark_plotly_layout("CICIDS2017 Network Flow Class Breakdown", height=320))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("❌ Could not automatically detect a target label column (e.g. 'Label'). Please check column naming.")

    # Data Preview & Summary Statistics
    st.markdown("#### 📋 Data Sample & Descriptive Statistics")
    tab_prev, tab_stats, tab_cols = st.tabs(["Data Preview (Top 10 Rows)", "Numeric Feature Statistics", "Column Manifest"])
    
    with tab_prev:
        st.dataframe(df.head(10), use_container_width=True)

    with tab_stats:
        num_df = df.select_dtypes(include=[np.number])
        if not num_df.empty:
            st.dataframe(num_df.describe().T.round(3), use_container_width=True)
        else:
            st.info("No numeric columns found.")

    with tab_cols:
        col_info = pd.DataFrame({
            "Column Name": list(df.columns),
            "Data Type": [str(t) for t in df.dtypes],
            "Null Count": [int(df[c].isna().sum()) for c in df.columns],
            "Unique Values": [int(df[c].nunique()) for c in df.columns],
        })
        st.dataframe(col_info, use_container_width=True)
