"""
Unit tests for attack-wise analysis and missing category handling in XAI-IDS.
"""

import pytest
import numpy as np
import pandas as pd

from src.attack_analysis import summarize_robustness_metrics, RobustnessAnalyzer
from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment


def test_summarize_robustness_metrics():
    # Empty list
    s_empty = summarize_robustness_metrics([])
    assert s_empty["count"] == 0
    assert s_empty["mean"] is None

    # Valid values
    vals = [0.80, 0.85, 0.90, 0.95]
    s_valid = summarize_robustness_metrics(vals)
    assert s_valid["count"] == 4
    assert s_valid["mean"] == pytest.approx(0.875)
    assert s_valid["min"] == 0.80
    assert s_valid["max"] == 0.95


def test_missing_attack_category_handling():
    # Synthetic dataset with BENIGN and FTP-Patator only (SSH-Patator is absent)
    np.random.seed(42)
    n = 60
    X_test = pd.DataFrame({
        "Destination Port": np.random.choice([80, 21], size=n),
        "Flow Duration": np.random.exponential(100, size=n).astype(int),
    })
    y_raw_test = pd.Series(["BENIGN"] * 40 + ["FTP-Patator"] * 20)
    y_test = (y_raw_test != "BENIGN").astype(int)

    trainer = IDSModelTrainer(hyperparameters={"n_estimators": 10, "max_depth": 3, "random_state": 42})
    trainer.train(X_test, y_test)
    shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
    pert_exp = PerturbationExperiment(trainer, shap_mgr, training_df=X_test)
    analyzer = RobustnessAnalyzer(pert_exp)

    # Request FTP-Patator AND SSH-Patator
    results = analyzer.run_attack_wise_suite(
        X_test=X_test,
        y_raw_test=y_raw_test,
        target_feature="Destination Port",
        target_attacks=["FTP-Patator", "SSH-Patator"],
        max_samples_per_attack=5,
        n_candidates=5,
    )

    # SSH-Patator must be flagged as unavailable, NOT substituted silently
    assert len(results["unavailable_attacks"]) == 1
    assert results["unavailable_attacks"][0]["attack_name"] == "SSH-Patator"

    # FTP-Patator must have been evaluated
    assert len(results["attack_summaries"]) == 1
    assert results["attack_summaries"][0]["attack_category"] == "FTP-Patator"
    assert results["attack_summaries"][0]["evaluated_samples"] > 0
