"""
Unit tests for prediction preservation checks and perturbation experiments in XAI-IDS.
"""

import pytest
import numpy as np
import pandas as pd

from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment


@pytest.fixture
def trained_pipeline_fixture():
    # Create small synthetic dataset
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "Destination Port": np.random.choice([80, 443, 21, 22], size=n),
        "Flow Duration": np.random.exponential(1000, size=n).astype(int),
        "Fwd PSH Flags": np.random.choice([0, 1], size=n),
        "Total Fwd Packets": np.random.poisson(5, size=n) + 1,
    })
    # Target: port 21/22 or flag 1 is attack (1), otherwise benign (0)
    y = ((df["Destination Port"].isin([21, 22])) | (df["Fwd PSH Flags"] == 1)).astype(int)

    trainer = IDSModelTrainer(hyperparameters={"n_estimators": 20, "max_depth": 3, "random_state": 42})
    trainer.train(df, y)

    shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
    pert_exp = PerturbationExperiment(trainer, shap_mgr, training_df=df)

    return df, y, trainer, shap_mgr, pert_exp


def test_prediction_preservation_workflow(trained_pipeline_fixture):
    df, y, trainer, shap_mgr, pert_exp = trained_pipeline_fixture

    baseline_record = df.iloc[0]
    orig_pred = int(trainer.predict(pd.DataFrame([baseline_record]))[0])

    res = pert_exp.run_single_feature_experiment(
        baseline_record=baseline_record,
        feature_name="Destination Port",
        strategy="observed_training",
        n_candidates=15,
        random_seed=42,
        only_preserve_predictions=False,
    )

    assert res["attempted_count"] > 0
    assert res["valid_count"] > 0
    assert res["preserved_count"] + res["altered_count"] == res["valid_count"]

    # Verify that each record marked preserved has equal original and perturbed predictions
    for r in res["perturbation_records"]:
        if r["is_valid"]:
            if r["prediction_preserved"]:
                assert r["perturbed_pred"] == orig_pred
            else:
                assert r["perturbed_pred"] != orig_pred

    # Check ERS scores are valid numbers
    for score in res["ers_scores"]:
        assert 0.0 <= score <= 1.0


def test_fixed_model_no_retraining(trained_pipeline_fixture):
    df, y, trainer, shap_mgr, pert_exp = trained_pipeline_fixture
    initial_model = trainer.model

    baseline_record = df.iloc[5]
    pert_exp.run_single_feature_experiment(
        baseline_record=baseline_record,
        feature_name="Flow Duration",
        strategy="bounded_numeric",
        n_candidates=10,
        random_seed=42,
    )

    # Model reference must remain exactly unchanged
    assert trainer.model is initial_model
