"""
Page 6: Feature Perturbation Lab for XAI-IDS.
Interactive controlled perturbation experiment with domain constraint validation,
prediction preservation testing, and real-time ERS calculation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, render_empty_state, get_dark_plotly_layout
from src.config import PALETTE, SYNOPSIS_KEY_FEATURES, CONFIDENCE_TOLERANCES, MARGIN_TOLERANCES
from src.confidence_validator import tolerance_key, margin_tolerance_key
from src.network_constraints import RULES_BY_ID
from src.validation import find_matching_feature, format_rate
from src.perturbation import PerturbationExperiment
from src.report_generator import export_perturbations_csv

st.set_page_config(page_title="Perturbation Lab | XAI-IDS", page_icon="🧪", layout="wide")
apply_theme()
render_header("Constrained Feature Perturbation Lab & Prediction-Preservation Check")

if st.session_state.model_trainer is None or st.session_state.shap_manager is None:
    render_empty_state(
        step_title="Model & SHAP Initialization",
        instruction="Please train the XGBoost model and verify SHAP explanations before launching perturbation experiments.",
        target_page="3_Model_Training",
    )
    st.stop()

split_data = st.session_state.processed_data
X_train = split_data["X_train"]
X_test = split_data["X_test"]
y_test = split_data["y_test"]
y_raw_test = split_data["y_raw_test"]
trainer = st.session_state.model_trainer
shap_mgr = st.session_state.shap_manager

if st.session_state.perturbation_experiment is None:
    pert_exp = PerturbationExperiment(trainer, shap_mgr, training_df=X_train)
    st.session_state.perturbation_experiment = pert_exp
else:
    pert_exp = st.session_state.perturbation_experiment

st.markdown("### 🧪 Interactive Perturbation Experiment Setup")

# Configuration Columns
c_exp1, c_exp2 = st.columns(2)

with c_exp1:
    st.markdown("#### 1. Baseline Test Instance")
    test_idx = st.number_input("Test Record Index", min_value=0, max_value=len(X_test) - 1, value=0, step=1)
    baseline_record = X_test.iloc[test_idx]
    orig_pred = int(trainer.predict(pd.DataFrame([baseline_record])[trainer.feature_names_])[0])
    orig_proba = trainer.predict_proba(pd.DataFrame([baseline_record])[trainer.feature_names_])[0]

    st.markdown(
        f"""
        <div style="background:{PALETTE['bg_card']}; border:1px solid {PALETTE['border']}; padding:10px 14px; border-radius:6px; font-size:0.88rem;">
            <b>Selected Flow #{test_idx}:</b> True Label: <b>{y_raw_test.iloc[test_idx]}</b> | 
            Prediction: <span class="metric-badge {'badge-attack' if orig_pred == 1 else 'badge-benign'}">
                {'Attack (1)' if orig_pred == 1 else 'Benign (0)'}
            </span> | P(Attack): <b>{orig_proba[1]:.4f}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c_exp2:
    st.markdown("#### 2. Target Feature & Strategy")
    # Identify synopsis features available in columns
    available_cols = list(X_test.columns)
    default_feature = find_matching_feature("Destination Port", available_cols) or available_cols[0]
    
    target_feature = st.selectbox(
        "Feature to Perturb",
        options=available_cols,
        index=available_cols.index(default_feature) if default_feature in available_cols else 0,
        help="Select any continuous, count, or categorical network flow feature.",
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        strategy = st.selectbox(
            "Perturbation Strategy",
            options=["observed_training", "bounded_numeric"],
            format_func=lambda x: "Observed Domain Values (Training Distribution)" if x == "observed_training" else "Bounded Numerical Step",
            help="Prioritises empirical domain values observed in training traffic.",
        )
    with col_s2:
        n_candidates = st.slider("Number of Candidates", min_value=5, max_value=50, value=20, step=5)

col_q1, col_qm, col_q0, col_q2 = st.columns([1, 1, 1, 2])
with col_q1:
    pert_seed = st.number_input("Perturbation Seed", value=42, step=1)
with col_qm:
    perturbation_mode = st.selectbox(
        "Apply candidate value",
        options=["single", "coupled"],
        format_func=lambda x: "Single feature only" if x == "single"
        else "Coupled (keep flow consistent)",
        help=(
            "Single changes only the selected feature. Coupled sets the selected feature to the "
            "same candidate value and adjusts the features that depend on it so the flow stays "
            "consistent (e.g. a new duration also rescales the four rate features). The audit "
            "log lists every extra feature changed and an overall input-change size."
        ),
    )
with col_q0:
    dependency_level = st.selectbox(
        "Dependency checks",
        options=["basic", "enhanced"],
        format_func=lambda x: "Basic (perturbed feature only)" if x == "basic"
        else "Enhanced (+ cross-feature CICFlowMeter rules)",
        help=(
            "Basic checks only the perturbed feature's own domain (e.g. ports 0-65535). "
            "Enhanced also checks the whole perturbed flow against cross-feature relationships "
            "that real CICIDS2017 flows satisfy (e.g. Flow Packets/s = packets / duration). "
            "Only rule failures introduced by the perturbation count. The rules are logged at "
            "both levels; this choice only decides which candidates count as valid."
        ),
    )
with col_q2:
    _filter_options = (["valid", "label"]
                       + [f"conf:{t}" for t in CONFIDENCE_TOLERANCES]
                       + [f"margin:{t}" for t in MARGIN_TOLERANCES])
    _filter_labels = {
        "valid": "All domain-valid candidates",
        "label": "Label preserved",
        **{f"conf:{t}": f"Label preserved + |ΔP(attack)| ≤ {t:g}" for t in CONFIDENCE_TOLERANCES},
        **{f"margin:{t}": f"Label preserved + |Δlog-odds| ≤ {t:g}" for t in MARGIN_TOLERANCES},
    }
    qualifying_filter = st.selectbox(
        "Candidates counted in headline ERS",
        options=_filter_options,
        index=1,
        format_func=lambda k: _filter_labels[k],
        help=(
            "ΔP is the change in the model's attack score (predict_proba), a model score rather "
            "than a calibrated probability. Δlog-odds is the change in the raw model output, the "
            "scale SHAP values sum to; it stays informative when P(attack) is saturated near 0 or 1. "
            "The profile table below always shows every tolerance on the same candidate pool."
        ),
    )
only_pres = qualifying_filter != "valid"
conf_tol = float(qualifying_filter.split(":")[1]) if ":" in qualifying_filter else None
conf_scale = "log-odds" if qualifying_filter.startswith("margin:") else "probability"

st.markdown("<br/>", unsafe_allow_html=True)

if st.button("⚡ Execute Controlled Perturbations", type="primary", use_container_width=True):
    with st.spinner("Generating constrained perturbations, evaluating model preservation, and computing ERS..."):
        exp_result = pert_exp.run_single_feature_experiment(
            baseline_record=baseline_record,
            feature_name=target_feature,
            strategy=strategy,
            n_candidates=n_candidates,
            random_seed=pert_seed,
            only_preserve_predictions=only_pres,
            confidence_tolerance=conf_tol,
            confidence_scale=conf_scale,
            dependency_level=dependency_level,
            perturbation_mode=perturbation_mode,
        )
        st.session_state["last_single_exp_result"] = exp_result
        mean_ers_str = f"{exp_result['mean_ers']:.4f}" if exp_result["mean_ers"] is not None else "N/A"
        st.session_state.experiment_log.append(
            f"Perturbed '{target_feature}' on instance #{test_idx} ({perturbation_mode}, {dependency_level} checks): "
            f"Preserved={exp_result['preserved_count']}/{exp_result['valid_count']} ({format_rate(exp_result['preservation_rate'])}), "
            f"Mean ERS={mean_ers_str}."
        )

# Render Experiment Results if available
if "last_single_exp_result" in st.session_state:
    res = st.session_state["last_single_exp_result"]

    st.markdown("---")
    st.markdown("### 📊 Perturbation & Prediction-Preservation Outcomes")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Attempted Candidates", f"{res['attempted_count']}")
    with m2:
        st.metric("Valid (Domain Constraints Met)", f"{res['valid_count']} (Invalid: {res['invalid_count']})")
    with m3:
        st.metric("Prediction-Preserved", f"{res['preserved_count']} / {res['valid_count']}")
    with m4:
        st.metric("Preservation Rate", format_rate(res['preservation_rate']))

    # Dependency validation outcome (logged at both levels)
    if "basic_valid_count" in res:
        _lvl = res.get("dependency_level", "basic")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.metric("Passed Basic Checks", f"{res['basic_valid_count']} / {res['attempted_count']}")
        with d2:
            st.metric("Also Pass Dependency Rules",
                      f"{res['basic_valid_count'] - res['dependency_failed_count']} / {res['basic_valid_count']}")
        with d3:
            st.metric("Dependency Pass Rate", format_rate(res["dependency_pass_rate"]))
        st.caption(
            f"Feature group: **{res.get('feature_group', 'other')}** · "
            f"Candidate values applied: **{res.get('perturbation_mode', 'single')}** · "
            f"Dependency level: **{_lvl}**. "
            + ("Dependency failures are excluded from the valid set."
               if _lvl == "enhanced" else
               "Dependency failures are shown for reference but do not affect validity at the basic level.")
            + " Passing the rules shows consistency with CSV-level feature definitions, not that a "
              "real packet sequence could produce the flow."
        )
        if res.get("baseline_rule_violations"):
            st.warning(
                "The original flow already violates: " + ", ".join(res["baseline_rule_violations"])
                + ". These pre-existing violations are not counted against perturbations."
            )
        if res.get("dependency_rule_counts"):
            rc_df = pd.DataFrame([
                {"Rule": rid, "Group": RULES_BY_ID[rid].group, "Relationship": RULES_BY_ID[rid].description,
                 "Candidates breaking it": n}
                for rid, n in res["dependency_rule_counts"].items()
            ])
            with st.expander(f"Dependency rules broken by these candidates ({len(rc_df)})", expanded=_lvl == "enhanced"):
                st.dataframe(rc_df, use_container_width=True, hide_index=True)

    _tol = res.get("confidence_tolerance")
    st.caption(
        f"Headline ERS uses {res['qualifying_count']} qualifying candidates"
        + ((f" (label preserved and |Δlog-odds| ≤ {_tol:g})." if res.get("confidence_scale") == "log-odds"
            else f" (label preserved and |ΔP(attack)| ≤ {_tol:g}).") if _tol is not None else ".")
    )
    ers_m1, ers_m2, ers_m3 = st.columns(3)
    with ers_m1:
        st.metric("Mean Operational ERS", f"{res['mean_ers']:.4f}" if res['mean_ers'] is not None else "N/A")
    with ers_m2:
        st.metric("Median Operational ERS", f"{res['median_ers']:.4f}" if res['median_ers'] is not None else "N/A")
    with ers_m3:
        st.metric("Standard Deviation ERS", f"{res['std_ers']:.4f}" if res['std_ers'] is not None else "N/A")

    # Scatter plot of Perturbed Feature Value vs ERS
    valid_recs = [r for r in res["perturbation_records"] if r["is_valid"] and r["ers"] is not None]
    if valid_recs:
        p_df = pd.DataFrame(valid_recs)
        
        fig_scatter = px.scatter(
            p_df,
            x="perturbed_value",
            y="ers",
            color="prediction_preserved",
            color_discrete_map={True: PALETTE["accent_cyan"], False: PALETTE["danger"]},
            labels={"perturbed_value": f"Perturbed '{res['feature_name']}' Value", "ers": "Operational ERS"},
            title=f"Explanation Robustness vs Perturbed Feature Value (Original = {res['original_value']:.1f})",
            hover_data=["perturbed_pred", "l1_distance", "magnitude"],
        )
        # Add baseline line
        fig_scatter.add_vline(x=res["original_value"], line_dash="dash", line_color=PALETTE["warning"], annotation_text="Original Baseline")
        fig_scatter.update_layout(get_dark_plotly_layout(f"ERS vs Perturbed '{res['feature_name']}'", height=380))
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info(
            "ℹ️ No prediction-preserving candidates with valid ERS scores were found for this configuration. "
            "Try increasing the number of candidates, unchecking 'Only compute ERS for Prediction-Preserving Candidates', "
            "or selecting a different feature/strategy."
        )

    # Confidence-tolerance profile: every filter applied to the same candidate pool
    if res.get("confidence_profile"):
        st.markdown("#### 🎚️ Confidence-Tolerance Profile (same candidate pool)")
        st.caption(
            "Each row filters the same domain-valid candidates. Eligibility (how many candidates "
            "survive) and robustness (ERS on survivors) are shown separately. ERS is N/A when no "
            "candidate is eligible. ΔP is a model score change, not a calibrated probability; "
            "Δlog-odds is the change in the raw model output."
        )
        _fmt = lambda v: "N/A" if v is None else f"{v:.4f}"
        prof_df = pd.DataFrame([
            {
                "Scale": row.get("scale") or "—",
                "Filter": row["filter"],
                "Valid (pool)": row["n_valid"],
                "Label kept": row["n_label_kept"],
                "Eligible": row["n_eligible"],
                "Eligible / valid": format_rate(row["eligibility_rate"]),
                "Eligible / label kept": format_rate(row["retention_given_label"]),
                "Mean ERS": _fmt(row["mean_ers"]),
                "Median ERS": _fmt(row["median_ers"]),
                "Std ERS": _fmt(row["std_ers"]),
            }
            for row in res["confidence_profile"]
        ])
        st.dataframe(prof_df, use_container_width=True, hide_index=True)

    # Detailed Perturbation Candidate Table
    st.markdown("#### 📋 Complete Perturbation Candidates Audit Log")
    rec_table = pd.DataFrame(res["perturbation_records"])
    display_cols = [
        "perturbed_value", "realized_value", "coupled_feasible", "n_coupled_changes", "coupled_changes",
        "input_change_norm",
        "is_valid", "basic_valid", "dependency_valid", "dependency_introduced",
        "invalid_reason", "original_pred",
        "perturbed_pred", "prediction_preserved",
        "original_proba_attack", "perturbed_proba_attack", "abs_prob_change",
        *[tolerance_key(t) for t in res.get("confidence_tolerances", [])],
        "original_margin", "perturbed_margin", "abs_margin_change",
        *[margin_tolerance_key(t) for t in res.get("margin_tolerances", [])],
        "l1_distance", "magnitude", "ers",
    ]
    display_cols = [c for c in display_cols if c in rec_table.columns]
    st.dataframe(rec_table[display_cols].round(6), use_container_width=True)

    # CSV Download Button
    csv_text = export_perturbations_csv(res["perturbation_records"])
    st.download_button(
        "⬇️ Download Perturbation Experiment Results (CSV)",
        data=csv_text.encode("utf-8"),
        file_name=f"perturbation_exp_{res['feature_name']}.csv",
        mime="text/csv",
    )
