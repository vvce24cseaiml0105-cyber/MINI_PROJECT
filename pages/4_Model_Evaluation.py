"""
Page 4: Model Evaluation on Held-Out Test Data for XAI-IDS.
Computes Accuracy, Precision, Recall, F1, FPR, FNR, Confusion Matrix, ROC-AUC, and PR curves.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, render_empty_state, get_dark_plotly_layout
from src.config import PALETTE
from src.evaluation import evaluate_model_performance, get_metric_explanations

st.set_page_config(page_title="Model Evaluation | XAI-IDS", page_icon="📈", layout="wide")
apply_theme()
render_header("Empirical Model Evaluation on Held-Out Test Network Flows")

if st.session_state.model_trainer is None or st.session_state.model_trainer.model is None:
    render_empty_state(
        step_title="Model Training",
        instruction="Please train the XGBoost classifier in the Model Training page before evaluating test metrics.",
        target_page="3_Model_Training",
    )
    st.stop()

split_data = st.session_state.processed_data
X_test = split_data["X_test"]
y_test = split_data["y_test"]
trainer = st.session_state.model_trainer

# Compute or retrieve evaluation metrics
if st.session_state.evaluation_metrics is None:
    with st.spinner("Evaluating model predictions and probabilities on test set..."):
        y_pred = trainer.predict(X_test)
        y_proba = trainer.predict_proba(X_test)
        metrics = evaluate_model_performance(y_test, y_pred, y_proba)
        st.session_state.evaluation_metrics = metrics
        st.session_state.experiment_log.append(
            f"Evaluated model on test set: Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}."
        )
else:
    metrics = st.session_state.evaluation_metrics

st.markdown("### 📈 Test Set Classification Performance")

# Primary Metric Cards
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-value">{metrics['accuracy']:.4f}</div>
            <div class="metric-label">Accuracy ({metrics['accuracy']*100:.2f}%)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-value" style="color: {PALETTE['accent_blue']};">{metrics['precision']:.4f}</div>
            <div class="metric-label">Precision (Attack Class 1)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-value" style="color: {PALETTE['success']};">{metrics['recall']:.4f}</div>
            <div class="metric-label">Recall / Detection Rate</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-value" style="color: {PALETTE['accent_cyan']};">{metrics['f1_score']:.4f}</div>
            <div class="metric-label">F1-Score</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br/>", unsafe_allow_html=True)

# Secondary Error Rate Metrics
e1, e2, e3, e4 = st.columns(4)
with e1:
    st.metric("False Positive Rate (FPR)", f"{metrics['false_positive_rate']:.4f}", help="Benign flows falsely alerted as attacks")
with e2:
    st.metric("False Negative Rate (FNR)", f"{metrics['false_negative_rate']:.4f}", help="Attacks that evaded detection")
with e3:
    st.metric("ROC-AUC Score", f"{metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "N/A")
with e4:
    st.metric("Total Test Evaluated", f"{metrics['total_test_samples']:,} flows")

# Crucial Research Caveat Alert Box
st.markdown(
    f"""
    <div class="callout-box" style="border-left-color: {PALETTE['warning']};">
        <b>⚠️ Research Foundation Caveat:</b> While the classification metrics above demonstrate high empirical accuracy 
        on the test set, <b>strong classification scores do NOT guarantee explanation robustness</b>. 
        A classifier can achieve high accuracy while exhibiting severe sensitivity in its internal feature attribution weights.
    </div>
    """,
    unsafe_allow_html=True,
)

# Confusion Matrix and Curves
st.markdown("#### 🔬 Detailed Error Matrix & Diagnostic Curves")
col_cm, col_roc = st.columns([1, 1])

cm = metrics["confusion_matrix"]

with col_cm:
    st.markdown("##### Confusion Matrix (Counts)")
    cm_display = pd.DataFrame(
        [
            {"Actual": "Benign (0)", "Predicted Benign": cm["tn"], "Predicted Attack": cm["fp"]},
            {"Actual": "Attack (1)", "Predicted Benign": cm["fn"], "Predicted Attack": cm["tp"]},
        ]
    ).set_index("Actual")
    st.dataframe(cm_display, use_container_width=True)

    # Plotly heatmap for confusion matrix
    cm_arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig_cm = px.imshow(
        cm_arr,
        text_auto=True,
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        x=["Benign (0)", "Attack (1)"],
        y=["Benign (0)", "Attack (1)"],
        color_continuous_scale=[[0, "#0F172A"], [1, "#0284C7"]],
    )
    fig_cm.update_layout(get_dark_plotly_layout("Confusion Matrix Heatmap", height=280))
    st.plotly_chart(fig_cm, use_container_width=True)

with col_roc:
    st.markdown("##### ROC & Precision-Recall Curves")
    if metrics["roc_curve"] is not None:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=metrics["roc_curve"]["fpr"],
            y=metrics["roc_curve"]["tpr"],
            mode="lines",
            name=f"ROC (AUC = {metrics['roc_auc']:.4f})",
            line=dict(color=PALETTE["accent_cyan"], width=2.5),
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=PALETTE["text_muted"], dash="dash"),
        ))
        fig_roc.update_layout(
            get_dark_plotly_layout("ROC Curve", height=280),
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
        )
        st.plotly_chart(fig_roc, use_container_width=True)
    else:
        st.info("ROC Curve not available for single-class test distribution.")

# Classification Report Tab and Plain-Language Glossary
st.markdown("#### 📖 Plain-Language Evaluation Glossary & Full Report")
tab_rep, tab_gloss = st.tabs(["Full Classification Report", "Plain-Language Metric Explanations"])

with tab_rep:
    st.dataframe(pd.DataFrame(metrics["classification_report"]).T.round(4), use_container_width=True)

with tab_gloss:
    explanations = get_metric_explanations()
    for metric_name, desc in explanations.items():
        st.markdown(f"- **{metric_name}:** {desc}")
