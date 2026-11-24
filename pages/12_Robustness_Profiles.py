"""
Page 12: Robustness profiles across dependency and confidence conditions (E1-E4).
Reads a results folder written by experiments/run_robustness_profiles.py.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import apply_theme, render_header, get_dark_plotly_layout
from src.config import PALETTE, REPORTS_DIR
from src.validation import format_rate

st.set_page_config(page_title="Robustness Profiles | XAI-IDS", page_icon="📈", layout="wide")
apply_theme()
render_header("Robustness Profiles: Dependency Checks × Confidence Tolerance (E1–E4)")

# Categorical slots 1-2 (dark), validated on the app's dark surfaces: CVD ΔE 26.8, contrast >= 3:1
SERIES = {"single": "#3987e5", "coupled": "#d95926"}
SERIES_NAME = {"single": "Single feature, basic checks (E1/E3)", "coupled": "Coupled, enhanced checks (E2/E4)"}
SCALE_TITLE = {"probability": "Probability scale: |ΔP(attack)| ≤ t", "log-odds": "Log-odds scale: |Δlog-odds| ≤ t"}


def _fmt(v, d=4):
    return "N/A" if v is None or pd.isna(v) else f"{v:.{d}f}"


@st.cache_data(show_spinner=False)
def load_run(path: str):
    p = Path(path)
    read = lambda name: pd.read_csv(p / name) if (p / name).exists() else pd.DataFrame()  # noqa: E731
    meta = json.loads((p / "run_metadata.json").read_text(encoding="utf-8"))
    return meta, read("profile_overall.csv"), read("profile_by_class.csv"), read("profile_by_group.csv"), \
        read("paired_differences.csv")


runs = sorted([d for d in REPORTS_DIR.iterdir() if d.is_dir() and (d / "run_metadata.json").exists()],
              key=lambda d: d.stat().st_mtime, reverse=True)
if not runs:
    st.info(
        "No profile runs found in `reports/`. Create one from the project root with:\n\n"
        "`python -m experiments.run_robustness_profiles --csv <path to Tuesday CSV> --out reports/<name>`"
    )
    st.stop()

run_dir = st.selectbox("Results folder", runs, format_func=lambda d: d.name)
meta, overall, by_class, by_group, paired = load_run(str(run_dir))

# ---------------------------------------------------------------- run summary
s = meta["sampling"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records perturbed", f"{meta['n_records']}")
c2.metric("Candidates logged", f"{meta['n_candidates_logged']:,}")
c3.metric("Held-out accuracy", f"{meta['model']['held_out_accuracy']:.4%}")
c4.metric("Attack share in sample", f"{s['attack_share']:.0%}")
st.caption(
    f"Source: {s['source_file']} · sample {s['sampled_per_class']} (de-duplicated; attack flows all kept; "
    f"BENIGN at {s['benign_ratio']:g}× attacks) · features: {', '.join(meta['batch_config']['features'])} · "
    f"{meta['batch_config']['n_candidates']} candidates per record × feature × mode. "
    "Class balance is altered on purpose, so accuracy is not a deployment estimate. "
    "All intervals are 95% cluster-bootstrap intervals over records."
)

with st.expander("Run metadata (JSON)"):
    st.json(meta)

# ---------------------------------------------------------------- E1 vs E2
st.markdown("### 1. Dependency effect without a confidence filter (E1 vs E2)")
base = overall[overall["scale"].isna()].copy()
if not base.empty:
    tbl = pd.DataFrame({
        "Condition": base["label"],
        "Candidates": base["n_candidates"],
        "Valid": base["n_valid"],
        "Label kept": base["n_label_kept"],
        "Eligible": base["n_eligible"],
        "Eligible / candidates": base["eligibility_rate"].map(format_rate),
        "Cells with ≥1 eligible": base["cell_coverage"].map(format_rate),
        "Mean ERS": base["mean_ers"].map(_fmt),
        "95% CI": [f"[{_fmt(a)}, {_fmt(b)}]" for a, b in zip(base["ci_low"], base["ci_high"])],
    })
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    pe = paired[paired["a"].str.startswith("E1") & paired["b"].str.startswith("E2")]
    if not pe.empty:
        r = pe.iloc[0]
        st.markdown(
            f"**Matched comparison** on the {int(r['n_cells_matched'])} (record, feature) cells eligible under both "
            f"({int(r['n_records_matched'])} records): mean ERS E1 = {_fmt(r['mean_a_matched'])}, "
            f"E2 = {_fmt(r['mean_b_matched'])}; difference E2 − E1 = **{_fmt(r['mean_diff_b_minus_a'])}** "
            f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]. "
            f"Unpaired means over each condition's own eligible cells: E1 {_fmt(r['mean_a_unpaired'])}, "
            f"E2 {_fmt(r['mean_b_unpaired'])}."
        )

# ---------------------------------------------------------------- tolerance profiles
st.markdown("### 2. Confidence-tolerance profiles (E3, E4)")
st.caption(
    "Each tolerance filters the same candidates. The upper chart shows robustness among eligible candidates; "
    "the lower chart shows how much of the data that tolerance can describe at all. Dashed lines mark the "
    "label-only values (E1, E2). Tighter tolerances are not assumed to improve robustness."
)


def tolerance_figures(scale: str):
    prof = overall[overall["scale"] == scale]
    ref = overall[overall["scale"].isna()]
    f_ers = go.Figure(layout=get_dark_plotly_layout(f"Mean ERS — {SCALE_TITLE[scale]}", height=340))
    f_cov = go.Figure(layout=get_dark_plotly_layout("Cells with ≥1 eligible candidate", height=260))
    for mode in ("single", "coupled"):
        p = prof[prof["mode"] == mode].sort_values("tolerance")
        x = [f"{t:g}" for t in p["tolerance"]]
        err_hi = (p["ci_high"] - p["mean_ers"]).fillna(0)
        err_lo = (p["mean_ers"] - p["ci_low"]).fillna(0)
        f_ers.add_trace(go.Scatter(
            x=x, y=p["mean_ers"], mode="lines+markers", name=SERIES_NAME[mode],
            line=dict(color=SERIES[mode], width=2), marker=dict(size=9, color=SERIES[mode],
                                                                 line=dict(width=2, color=PALETTE["bg_main"])),
            error_y=dict(type="data", array=err_hi, arrayminus=err_lo, color=SERIES[mode], thickness=1.5, width=4),
            customdata=list(zip(p["ci_low"], p["ci_high"], p["n_cells_eligible"], p["n_eligible"])),
            hovertemplate=("t = %{x}<br>Mean ERS %{y:.4f}<br>95% CI [%{customdata[0]:.4f}, %{customdata[1]:.4f}]"
                           "<br>%{customdata[2]} cells · %{customdata[3]} candidates<extra>%{fullData.name}</extra>"),
        ))
        r = ref[ref["mode"] == mode]
        if not r.empty and pd.notna(r.iloc[0]["mean_ers"]):
            f_ers.add_hline(y=r.iloc[0]["mean_ers"], line=dict(color=SERIES[mode], width=1, dash="dash"),
                            annotation_text=f"{r.iloc[0]['condition']} label only",
                            annotation_font_color=PALETTE["text_secondary"], annotation_position="top left")
        f_cov.add_trace(go.Scatter(
            x=x, y=p["cell_coverage"] * 100, mode="lines+markers", name=SERIES_NAME[mode], showlegend=False,
            line=dict(color=SERIES[mode], width=2), marker=dict(size=9, color=SERIES[mode]),
            customdata=list(zip(p["n_cells_eligible"], p["n_cells"])),
            hovertemplate="t = %{x}<br>%{y:.1f}% of cells (%{customdata[0]} / %{customdata[1]})<extra>%{fullData.name}</extra>",
        ))
    f_ers.update_layout(xaxis_title="Tolerance t", yaxis_title="Mean ERS (95% CI)", hovermode="closest",
                        legend=dict(orientation="h", y=-0.25, font=dict(color=PALETTE["text_secondary"])))
    f_cov.update_layout(xaxis_title="Tolerance t", yaxis_title="% of cells", yaxis_range=[0, 105])
    return f_ers, f_cov, prof


col_p, col_m = st.columns(2)
for col, scale in ((col_p, "probability"), (col_m, "log-odds")):
    with col:
        f_ers, f_cov, prof = tolerance_figures(scale)
        st.plotly_chart(f_ers, use_container_width=True)
        st.plotly_chart(f_cov, use_container_width=True)
        with st.expander(f"Table view — {scale} scale"):
            st.dataframe(prof[["condition", "mode", "tolerance", "n_candidates", "n_valid", "n_label_kept",
                               "n_eligible", "eligibility_rate", "n_cells_eligible", "cell_coverage",
                               "mean_ers", "ci_low", "ci_high"]].round(4), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- breakdowns
st.markdown("### 3. Breakdown by traffic class or feature group")
bc1, bc2 = st.columns(2)
with bc1:
    dim = st.radio("Group by", ["Traffic class", "Feature group"], horizontal=True)
labels = overall["label"].tolist()
with bc2:
    chosen = st.selectbox("Condition pair (single vs coupled)",
                          [l for l in labels if l.startswith("E1") or l.startswith("E3")],
                          format_func=lambda l: l.split(":")[1].strip().replace("single, basic, ", ""))
frame, gcol = (by_class, "true_class") if dim == "Traffic class" else (by_group, "feature_group")
if not frame.empty:
    row = overall[overall["label"] == chosen].iloc[0]
    partner_name = "E2" if row["condition"] == "E1" else "E4"
    same = lambda d: (d["scale"].fillna("none") == (row["scale"] if pd.notna(row["scale"]) else "none")) & \
        (d["tolerance"].fillna(-1) == (row["tolerance"] if pd.notna(row["tolerance"]) else -1))  # noqa: E731
    sub = frame[same(frame) & frame["condition"].isin([row["condition"], partner_name])]
    groups = sorted(sub[gcol].unique())
    fig = go.Figure(layout=get_dark_plotly_layout(f"Mean ERS by {dim.lower()}", height=110 + 46 * len(groups)))
    for mode in ("single", "coupled"):
        d = sub[sub["mode"] == mode].set_index(gcol).reindex(groups)
        fig.add_trace(go.Scatter(
            y=groups, x=d["mean_ers"], mode="markers", name=SERIES_NAME[mode],
            marker=dict(size=10, color=SERIES[mode], line=dict(width=2, color=PALETTE["bg_main"])),
            error_x=dict(type="data", array=(d["ci_high"] - d["mean_ers"]).fillna(0),
                         arrayminus=(d["mean_ers"] - d["ci_low"]).fillna(0), color=SERIES[mode], thickness=1.5, width=4),
            customdata=list(zip(d["ci_low"], d["ci_high"], d["n_cells_eligible"], d["cell_coverage"])),
            hovertemplate=("%{y}<br>Mean ERS %{x:.4f}<br>95% CI [%{customdata[0]:.4f}, %{customdata[1]:.4f}]"
                           "<br>%{customdata[2]} cells (coverage %{customdata[3]:.0%})<extra>%{fullData.name}</extra>"),
        ))
    fig.update_layout(xaxis_title="Mean ERS (95% CI)", legend=dict(orientation="h", y=-0.3),
                      yaxis=dict(autorange="reversed", gridcolor=PALETTE["border"]))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Groups with no eligible cells under a condition have no marker (N/A), not a zero.")
    with st.expander("Table view"):
        st.dataframe(sub[[gcol, "condition", "mode", "tolerance", "n_eligible", "n_cells_eligible",
                          "cell_coverage", "mean_ers", "ci_low", "ci_high"]].round(4),
                     use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- paired differences
st.markdown("### 4. Matched comparisons")
if not paired.empty:
    show = paired.copy()
    show["Difference (b − a) [95% CI]"] = [f"{_fmt(d)} [{_fmt(l)}, {_fmt(h)}]"
                                           for d, l, h in zip(show["mean_diff_b_minus_a"], show["ci_low"], show["ci_high"])]
    st.dataframe(show[["a", "b", "n_cells_matched", "n_records_matched", "mean_a_matched", "mean_b_matched",
                       "Difference (b − a) [95% CI]", "mean_a_unpaired", "mean_b_unpaired"]].round(4),
                 use_container_width=True, hide_index=True)
    st.caption("Differences use only cells eligible under both conditions; unpaired means show the selection effect.")
