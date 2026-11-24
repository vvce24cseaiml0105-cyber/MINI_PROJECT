"""
Page 3: XGBoost Classifier Training for XAI-IDS.
Configures hyperparameters, fits on training split, verifies feature alignment, and saves native model artifacts.
"""

import streamlit as st
import pandas as pd
import json

from src.ui_helpers import apply_theme, render_header, render_empty_state
from src.config import PALETTE, DEFAULT_XGB_PARAMS, ARTIFACTS_DIR
from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment
from src.attack_analysis import RobustnessAnalyzer

st.set_page_config(page_title="Model Training | XAI-IDS", page_icon="🧠", layout="wide")
apply_theme()
render_header("XGBoost Binary Classifier Training & Parameter Configuration")

if st.session_state.processed_data is None:
    render_empty_state(
        step_title="Data Preprocessing",
        instruction="Please execute the preprocessing and partitioning pipeline in the Data Preprocessing page before training the classifier.",
        target_page="2_Preprocessing",
    )
    st.stop()

split_data = st.session_state.processed_data
X_train = split_data["X_train"]
y_train = split_data["y_train"]
X_test = split_data["X_test"]
y_test = split_data["y_test"]

st.markdown("### 🧠 Model Architecture & Training Interface")

# Dataset dimensions card
st.markdown(
    f"""
    <div class="xai-card">
        <div class="xai-card-title">📦 Partition Dimensions & Target Distribution</div>
        <div style="display: flex; gap: 2rem; margin-top: 0.5rem; font-size: 0.95rem;">
            <div><b>Training Set:</b> {len(X_train):,} samples</div>
            <div><b>Test Set:</b> {len(X_test):,} samples</div>
            <div><b>Engineered Features:</b> {len(X_train.columns)}</div>
            <div><b>Train Benign (0):</b> {(y_train == 0).sum():,}</div>
            <div><b>Train Attack (1):</b> {(y_train == 1).sum():,}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Hyperparameter configuration
st.markdown("#### ⚙️ Configurable XGBoost Hyperparameters")
col_p1, col_p2, col_p3 = st.columns(3)

with col_p1:
    n_estimators = st.slider("Number of Boosting Trees (n_estimators)", min_value=20, max_value=300, value=100, step=10)
    max_depth = st.slider("Maximum Tree Depth (max_depth)", min_value=2, max_value=12, value=6, step=1)

with col_p2:
    learning_rate = st.slider("Learning Rate (eta)", min_value=0.01, max_value=0.50, value=0.10, step=0.01)
    subsample = st.slider("Row Subsampling Ratio (subsample)", min_value=0.5, max_value=1.0, value=0.8, step=0.05)

with col_p3:
    colsample_bytree = st.slider("Feature Subsampling Ratio (colsample_bytree)", min_value=0.5, max_value=1.0, value=0.8, step=0.05)
    random_state = st.number_input("Model Random Seed", value=42, step=1)

hyperparameters = {
    "n_estimators": n_estimators,
    "max_depth": max_depth,
    "learning_rate": learning_rate,
    "subsample": subsample,
    "colsample_bytree": colsample_bytree,
    "random_state": int(random_state),
    "eval_metric": "logloss",
    "tree_method": "hist",
}

st.markdown("<br/>", unsafe_allow_html=True)

btn_train = st.button("🚀 Train XGBoost Classifier", type="primary", use_container_width=True)

if btn_train:
    with st.spinner("Training XGBoost binary classifier on training partition..."):
        trainer = IDSModelTrainer(hyperparameters=hyperparameters)
        meta = trainer.train(X_train, y_train, feature_names=list(X_train.columns))

        # Save native artifact safely
        saved_path = trainer.save_model_artifact()

        # Initialize downstream components with the newly trained model
        shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
        pert_exp = PerturbationExperiment(trainer, shap_mgr, training_df=X_train)
        rob_analyzer = RobustnessAnalyzer(pert_exp)

        st.session_state.model_trainer = trainer
        st.session_state.shap_manager = shap_mgr
        st.session_state.perturbation_experiment = pert_exp
        st.session_state.robustness_analyzer = rob_analyzer
        
        # Reset downstream metrics
        st.session_state.evaluation_metrics = None
        st.session_state.feature_analysis_results = None
        st.session_state.attack_analysis_results = None

        st.session_state.experiment_log.append(
            f"Trained XGBoost model ({n_estimators} trees, depth {max_depth}) in {meta['training_duration_seconds']}s."
        )

    st.success(f"✅ XGBoost classifier trained successfully in {meta['training_duration_seconds']:.3f} seconds! Artifact saved to '{saved_path.name}'.")
    st.rerun()

# Display Training Status and Metadata
if st.session_state.model_trainer is not None and st.session_state.model_trainer.model is not None:
    trainer = st.session_state.model_trainer
    meta = trainer.train_metadata_

    st.markdown("---")
    st.markdown("### 📋 Model Status & Training Verification")

    tm1, tm2, tm3, tm4 = st.columns(4)
    with tm1:
        st.metric("Training Status", "Fitted & Active")
    with tm2:
        st.metric("Training Duration", f"{meta.get('training_duration_seconds', 0):.3f}s")
    with tm3:
        st.metric("Feature Count", f"{meta.get('n_features')}")
    with tm4:
        st.metric("Safe Format", "Native JSON")

    st.info(
        "🛡️ **Scientific Integrity Note:** The test set was strictly held out and not used for model fitting. "
        "During all subsequent perturbation experiments, this exact fixed trained model is used without retraining."
    )

    with st.expander("🔍 View Serialized Training Metadata"):
        st.json(meta)
