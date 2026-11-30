"""
Page 13: Gap extensions - explanation-directed search under label and confidence preservation,
and robustness of LIME and counterfactual explanations (AL-Essa et al., 2026, future work 1 and 3).
Reads reports/gaps/summary (experiments/summarize_gaps.py) and per-seed folders.
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import apply_theme, render_header, get_dark_plotly_layout
from src.config import REPORTS_DIR

st.set_page_config(page_title="Gap Extensions | XAI-IDS", page_icon="🎯", layout="wide")
apply_theme()
render_header("Gap Extensions: Explanation-Directed Search and Other Explanation Types")

SERIES = {"single": "#3987e5", "coupled": "#d95926"}
GAPS = REPORTS_DIR / "gaps"
SUMMARY = GAPS / "summary"

st.markdown(
    "These experiments address two open items from AL-Essa et al. (2026, *Discover AI* 6:1811, Sect. 5). "
    "**Gap 1:** a search that tries to move the SHAP explanation as far as possible while the label (and, "
    "optionally, the log-odds within a tolerance) stays the same, run unconstrained and with "
    "dependency-consistent edits only, against a random walk with the same query budget. "
    "**Gap 3:** the same perturbations explained with LIME (a local surrogate) and a counterfactual explainer."
)

runs = sorted(p.parent for p in GAPS.rglob("run_metadata.json")) if GAPS.exists() else []
if not runs:
    st.info("No gap-extension runs found. Run `bash experiments/gaps_launch.sh`, then "
            "`python -m experiments.summarize_gaps` (see README).")
    st.stop()


@st.cache_data(show_spinner=False)
def read(path: str):
    return pd.read_csv(path)


run = st.selectbox("Seed run", runs, format_func=lambda p: str(p.relative_to(GAPS)))

st.markdown("### 1 · Explanation-directed search (gap 1)")
if (run / "attack_summary.csv").exists():
    s = read(str(run / "attack_summary.csv"))
    metric = st.radio("Metric", ["ers", "top5_overlap", "cosine", "top1_changed", "input_change_norm"], horizontal=True,
                      format_func={"ers": "ERS", "top5_overlap": "Top-5 overlap", "cosine": "Cosine",
                                   "top1_changed": "Top feature changed (share)",
                                   "input_change_norm": "Input change (L1, std units)"}.get)
    d = s[s.metric == metric]
    fig = go.Figure()
    for mode in ("single", "coupled"):
        for pol in ("random", "guided"):
            p = d[(d["mode"] == mode) & (d.policy == pol)]
            fig.add_trace(go.Scatter(
                x=p["constraint"], y=p["mean"], mode="markers",
                error_y=dict(type="data", symmetric=False, array=p["ci_high"] - p["mean"], arrayminus=p["mean"] - p["ci_low"]),
                marker=dict(size=11, symbol="circle" if mode == "single" else "square",
                            color=SERIES[mode] if pol == "guided" else "rgba(0,0,0,0)",
                            line=dict(color=SERIES[mode], width=2)),
                name=f"{'Unconstrained' if mode == 'single' else 'Dependency-constrained'} · "
                     f"{'explanation-directed' if pol == 'guided' else 'random walk'}",
                hovertemplate="%{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>"))
    fig.update_layout(**get_dark_plotly_layout(), height=420, scattermode="group",
                      yaxis_title="Mean over records (95% CI)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    if (run / "attack_contrasts.csv").exists():
        c = read(str(run / "attack_contrasts.csv"))
        st.markdown("**Paired contrasts (per record)**: *optimisation* = how much further the targeted search "
                    "moves the explanation than a random walk; *constraint* = dependency-constrained minus unconstrained.")
        st.dataframe(c[c.metric == metric].round(4), hide_index=True, width="stretch")
else:
    st.info("This run has no attack results (part A not run).")

st.markdown("### 2 · Other explanation types (gap 3)")
if (run / "alt_summary.csv").exists():
    a = read(str(run / "alt_summary.csv"))
    st.caption("lime_*: original and perturbed explained with different random seeds (includes LIME's own noise; "
               "compare with the noise-floor rows). lime_crn_*: same seed for both. cf_*: counterfactual agreement "
               "(feature-set Jaccard, same first feature, and whether the original counterfactual still flips the "
               "perturbed flow).")
    st.dataframe(a.round(4), hide_index=True, width="stretch")
else:
    st.info("This run has no explainer-comparison results (part B not run).")

if SUMMARY.exists():
    st.markdown("### 3 · Across seeds")
    for img in ("attack_levels.png", "alt_differences.png"):
        if (SUMMARY / img).exists():
            st.image(str(SUMMARY / img))
    if (SUMMARY / "tables.md").exists():
        st.download_button("⬇️ Download gap-extension tables (Markdown)", data=(SUMMARY / "tables.md").read_bytes(),
                           file_name="xai_ids_gap_tables.md", mime="text/markdown")
