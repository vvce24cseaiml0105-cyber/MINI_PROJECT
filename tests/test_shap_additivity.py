"""
SHAP local accuracy: sum(SHAP) + expected_value must equal the model's raw margin.
Guards against TreeExplainer reporting a stale expected_value (logit(base_score))
before its first shap_values() call.
"""

import numpy as np
import pandas as pd

from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager


def _imbalanced_model():
    # Imbalanced classes make base_score differ clearly from the mean tree output
    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({"a": rng.rand(n), "b": rng.rand(n), "c": rng.randint(0, 5, n).astype(float)})
    y = ((X["a"] > 0.9) | (X["c"] == 4) & (X["b"] > 0.7)).astype(int)
    tr = IDSModelTrainer(hyperparameters={"n_estimators": 30, "max_depth": 3, "random_state": 0})
    tr.train(X, y)
    return X, tr


def test_shap_sums_to_model_margin():
    X, tr = _imbalanced_model()
    sm = SHAPExplainerManager(tr.model, tr.feature_names_)
    margins = tr.predict_margin(X.iloc[:40])
    for i in range(40):
        assert sm.additivity_gap(X.iloc[i], margins[i]) < 1e-4


def test_expected_value_is_not_stale_base_score():
    X, tr = _imbalanced_model()
    sm = SHAPExplainerManager(tr.model, tr.feature_names_)
    # expected_value must not depend on whether shap_values was called before reading it
    sm.extract_shap_vector_for_sample(X.iloc[0])
    assert abs(sm.expected_value_ - sm._extract_expected_value()) < 1e-9


def test_predict_margin_matches_probability():
    X, tr = _imbalanced_model()
    m = tr.predict_margin(X.iloc[:20])
    p = tr.predict_proba(X.iloc[:20])[:, 1]
    np.testing.assert_allclose(1 / (1 + np.exp(-m)), p, rtol=1e-5, atol=1e-6)
