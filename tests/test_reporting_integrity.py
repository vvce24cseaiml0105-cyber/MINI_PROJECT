"""
Tests for reporting-integrity fixes:
- undefined rates and statistics are reported as N/A (None), never as 0
- leakage-free preprocessing fits imputation and duplicate-column checks on training data only
"""

import numpy as np
import pandas as pd

from src.validation import safe_rate, format_rate, rate_to_percent
from src.attack_analysis import summarize_robustness_metrics
from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment
from src.preprocessing import PreprocessingPipeline


# ---------- N/A handling ----------

def test_safe_rate_zero_denominator_is_none():
    assert safe_rate(0, 0) is None
    assert safe_rate(3, 0) is None
    assert safe_rate(1, 4) == 0.25
    assert safe_rate(0, 5) == 0.0  # a genuine zero rate stays zero


def test_format_rate_and_plot_conversion():
    assert format_rate(None) == "N/A"
    assert format_rate(float("nan")) == "N/A"
    assert format_rate(0.5) == "50.0%"
    assert format_rate(0.12345, 2) == "12.35%"
    assert np.isnan(rate_to_percent(None))
    assert rate_to_percent(0.5) == 50.0


def test_single_value_std_is_undefined():
    stats = summarize_robustness_metrics([0.9])
    assert stats["count"] == 1
    assert stats["std"] is None
    assert summarize_robustness_metrics([])["mean"] is None


def test_no_valid_candidates_gives_na_not_zero():
    rng = np.random.RandomState(0)
    n = 60
    df = pd.DataFrame({
        "Destination Port": rng.choice([80, 443, 21, 22], size=n),
        "Flow Duration": rng.exponential(1000, size=n).astype(int),
    })
    y = df["Destination Port"].isin([21, 22]).astype(int)
    trainer = IDSModelTrainer(hyperparameters={"n_estimators": 10, "max_depth": 2, "random_state": 0})
    trainer.train(df, y)
    shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)

    # A constraint no value can satisfy -> every candidate is rejected
    impossible = {"destination_port": {"type": "integer", "min": 1, "max": 0}}
    exp = PerturbationExperiment(trainer, shap_mgr, training_df=df, feature_constraints=impossible)
    res = exp.run_single_feature_experiment(df.iloc[0], "Destination Port", n_candidates=5)

    assert res["valid_count"] == 0
    assert res["preservation_rate"] is None
    assert res["mean_ers"] is None
    assert res["std_ers"] is None


# ---------- Leakage-free preprocessing ----------

def _leak_probe_frame(n=200):
    """Feature 'Probe' has NaNs; its distribution differs sharply between rows so that
    medians fitted on all rows vs training rows only would differ."""
    rng = np.random.RandomState(1)
    probe = rng.uniform(0, 100, size=n)
    probe[rng.choice(n, size=20, replace=False)] = np.nan
    return pd.DataFrame({
        "Probe": probe,
        "Other": np.arange(n, dtype=float),
        "Label": ["BENIGN"] * (n // 2) + ["FTP-Patator"] * (n // 2),
    })


def test_imputation_fitted_on_training_partition_only():
    df = _leak_probe_frame()
    pipe = PreprocessingPipeline(missing_strategy="median", random_seed=7)
    split, summary = pipe.fit_transform_split(df)

    assert summary["fitted_on"] == "training partition only"
    assert not split["X_train"].isna().any().any()
    assert not split["X_test"].isna().any().any()

    # Recompute the training median from the raw (pre-imputation) training rows
    raw_pipe = PreprocessingPipeline(missing_strategy="median", random_seed=7)
    X, y, y_raw, _ = raw_pipe.fit_transform(df, defer_fitted_steps=True)
    raw_split = raw_pipe.split_data(X, y, y_raw)
    expected = float(raw_split["X_train"]["Probe"].median())

    assert pipe.imputation_values_["Probe"] == expected
    # Test rows that were missing must carry the TRAINING median
    test_missing = raw_split["X_test"]["Probe"].isna()
    assert test_missing.any()
    assert (split["X_test"].loc[test_missing, "Probe"] == expected).all()


def test_duplicate_columns_judged_on_training_partition():
    n = 100
    df = pd.DataFrame({
        "A": np.arange(n, dtype=float),
        "A_copy": np.arange(n, dtype=float),
        "B": np.random.RandomState(2).rand(n),
        "Label": ["BENIGN"] * 50 + ["SSH-Patator"] * 50,
    })
    pipe = PreprocessingPipeline(remove_duplicate_cols=True)
    split, summary = pipe.fit_transform_split(df)

    assert "A_copy" in summary["duplicate_columns_removed"]
    assert list(split["X_train"].columns) == list(split["X_test"].columns) == ["A", "B"]
    assert split["feature_names"] == ["A", "B"]
    assert summary["final_features"] == 2
