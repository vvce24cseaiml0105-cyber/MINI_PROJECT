"""
Page 5: SHAP Explainability Lab for XAI-IDS.
Local feature attribution, global importance rankings, and margin explanations via SHAP TreeExplainer.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui_helpers import apply_theme, render_header, render_empty_state, get_dark_plotly_layout
from src.config import PALETTE
from src.explainability import SHAPExplainerManager

st.set_page_config(page_title="SHAP Explainability | XAI-IDS", page_icon="🔍", layout="wide")
apply_theme()
render_header("SHAP TreeExplainer: Local Feature Attribution & Global Importance")

if st.session_state.model_trainer is None or st.session_state.model_trainer.model is None:
    render_empty_state(
        step_title="Model Training",
        instruction="Please train the XGBoost classifier in the Model Training page before generating SHAP explanations.",
        target_page="3_Model_Training",
    )
    st.stop()

split_data = st.session_state.processed_data
X_test = split_data["X_test"]
y_test = split_data["y_test"]
y_raw_test = split_data["y_raw_test"]
trainer = st.session_state.model_trainer

if st.session_state.shap_manager is None:
    with st.spinner("Initializing SHAP TreeExplainer..."):
        shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
        st.session_state.shap_manager = shap_mgr
else:
    shap_mgr = st.session_state.shap_manager

st.markdown("### 🔍 Test Record Selection & Local SHAP Attribution")

# Record Selector
col_sel1, col_sel2 = st.columns([1, 2])
with col_sel1:
    filter_choice = st.selectbox(
        "Filter Test Instances By Category",
        options=["All Test Records"] + list(y_raw_test.unique()),
    )
    if filter_choice == "All Test Records":
        valid_indices = list(range(len(X_test)))
    else:
        valid_indices = list(np.where(y_raw_test.values == filter_choice)[0])

    selected_test_idx = st.selectbox(
        "Select Test Instance Index",
        options=valid_indices,
        format_func=lambda idx: f"Index {idx} | True: {y_raw_test.iloc[idx]}",
    )

sample_row = X_test.iloc[selected_test_idx]
true_binary = int(y_test.iloc[selected_test_idx])
true_raw_attack = str(y_raw_test.iloc[selected_test_idx])

# Generate prediction and SHAP explanation
sample_df = pd.DataFrame([sample_row])[trainer.feature_names_]
pred_class = int(trainer.predict(sample_df)[0])
pred_proba = trainer.predict_proba(sample_df)[0]

with st.spinner("Calculating SHAP attributions via TreeExplainer..."):
    local_exp = shap_mgr.explain_instance(sample_row, record_id=selected_test_idx)

with col_sel2:
    st.markdown(
        f"""
        <div class="xai-card">
            <div class="xai-card-title">Instance #{selected_test_idx} Status</div>
            <div style="display: flex; gap: 1.5rem; margin-top: 0.5rem; font-size: 0.92rem;">
                <div><b>True Category:</b> <span class="metric-badge {'badge-attack' if true_binary == 1 else 'badge-benign'}">{true_raw_attack}</span></div>
                <div><b>Model Prediction:</b> <span class="metric-badge {'badge-attack' if pred_class == 1 else 'badge-benign'}">{'Attack (1)' if pred_class == 1 else 'Benign (0)'}</span></div>
                <div><b>P(Attack):</b> {pred_proba[1]:.4f}</div>
                <div><b>Base Expected Value:</b> {local_exp['expected_value']:.4f}</div>
            </div>
            <p style="margin: 0.5rem 0 0 0; font-size: 0.8rem; color: {PALETTE['text_muted']};">
                Explanation scale: Raw margin (log-odds). Positive SHAP pushes toward Attack (1); negative SHAP pushes toward Benign (0).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Local Feature Contribution Chart
st.markdown("#### 📊 Top Feature Contributions (Local Waterfall / Bar)")
contribs_df = pd.DataFrame(local_exp["contributions"]).head(15)

fig_bar = go.Figure()
colors = [PALETTE["danger"] if val > 0 else PALETTE["accent_blue"] for val in contribs_df["shap_value"]]

fig_bar.add_trace(go.Bar(
    x=contribs_df["shap_value"],
    y=contribs_df["feature"],
    orientation="h",
    marker=dict(color=colors),
    text=[f"Val={v:.1f} (SHAP={s:+.3f})" for v, s in zip(contribs_df["value"], contribs_df["shap_value"])],
    textposition="outside",
))
fig_bar.update_layout(
    get_dark_plotly_layout(f"Top SHAP Attributions for Flow Record #{selected_test_idx}", height=450),
    xaxis_title="SHAP Value (Contribution to Attack Class Margin)",
    yaxis_title="Feature Name",
    yaxis=dict(autorange="reversed"),
)
st.plotly_chart(fig_bar, use_container_width=True)

# Global Feature Importance Tab
st.markdown("---")
st.markdown("### 🌐 Global Feature Importance & Attribution Table")
tab_global, tab_table = st.tabs(["Global Feature Importance (Test Partition)", "Complete Local Attribution Table"])

with tab_global:
    with st.spinner("Computing global feature importance across test partition..."):
        glob_df = shap_mgr.compute_global_feature_importance(X_test, max_samples=150)
        
    fig_glob = px.bar(
        glob_df.head(15),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_abs_shap",
        color_continuous_scale=[[0, "#1E293B"], [1, "#06B6D4"]],
        title="Top 15 Globally Influential Features (Mean Absolute SHAP Value)",
    )
    fig_glob.update_layout(
        get_dark_plotly_layout("Global Feature Importance", height=420),
        yaxis=dict(autorange="reversed"),
        xaxis_title="Mean |SHAP Value|",
    )
    st.plotly_chart(fig_glob, use_container_width=True)

with tab_table:
    full_table = pd.DataFrame(local_exp["contributions"])[["feature", "value", "shap_value", "direction"]]
    full_table.columns = ["Feature Name", "Observed Value", "SHAP Attribution", "Directional Impact"]
    st.dataframe(full_table, use_container_width=True)

st.markdown(
    f"""
    <div style="font-size: 0.8rem; color: {PALETTE['text_muted']}; margin-top: 1rem;">
        🛡️ <b>Explainability Disclaimer:</b> SHAP feature attributions reflect mathematical credit assignment inside the 
        XGBoost tree ensemble; they do not establish causal physical relationships in raw network packets.
    </div>
    """,
    unsafe_allow_html=True,
)
