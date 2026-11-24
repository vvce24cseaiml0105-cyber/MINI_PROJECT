"""
Tests for explanation-similarity metrics and the SHAP repeatability floor (Phase 6).
"""

import numpy as np
import pandas as pd
import pytest

from src.robustness_metrics import (
    l1_distance, cosine_similarity, top_k_set, top_k_overlap, compare_explanations,
)
from src.shap_repeatability import repeatability_report
from src.validation import ERSError
from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager


def test_l1_and_cosine_basics():
    a, b = np.array([1.0, -2.0, 0.0]), np.array([1.0, -1.0, 1.0])
    assert l1_distance(a, b) == pytest.approx(2.0)
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert cosine_similarity(a, b) == pytest.approx(3 / (np.sqrt(5) * np.sqrt(3)))


def test_cosine_zero_vectors():
    z = np.zeros(3)
    assert cosine_similarity(z, z) == 1.0
    assert cosine_similarity(z, np.array([1.0, 0, 0])) is None


def test_cosine_is_scale_invariant_but_ers_is_not():
    a = np.array([3.0, 1.0, 0.5])
    m = compare_explanations(a, 2 * a)
    assert m["cosine"] == pytest.approx(1.0)
    assert m["ers"] == pytest.approx(1 - 4.5 / 13.5)


def test_top_k_set_ranks_by_magnitude_and_skips_zeros():
    v = np.array([0.1, -5.0, 0.0, 3.0, -0.2, 0.0, 2.0])
    s, tie = top_k_set(v, k=5)
    assert s == {1, 3, 6, 4, 0} and not tie
    s, _ = top_k_set(np.array([0.0, 2.0, 0.0]), k=5)
    assert s == {1}


def test_top_k_tie_at_boundary_flagged():
    v = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 0.5])      # positions 4 and 5 tie at the 5th rank
    s, tie = top_k_set(v, k=5)
    assert tie and s == {0, 1, 2, 3, 4}                        # tie broken by position
    _, tie = top_k_set(np.array([5.0, 4.0, 3.0, 3.0, 1.0, 0.5]), k=5)
    assert not tie                                             # tie inside the set does not matter


def test_top_k_overlap_values():
    a = np.array([5, 4, 3, 2, 1, 0, 0, 0], dtype=float)
    b = np.array([5, 4, 3, 0, 0, 2, 1, 0], dtype=float)
    assert top_k_overlap(a, b)[0] == pytest.approx(3 / 5)
    assert top_k_overlap(np.zeros(4), np.zeros(4))[0] == 1.0
    assert top_k_overlap(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))[0] == 0.0


def test_compare_explanations_keys_and_identity():
    a = np.array([0.3, -0.1, 0.7, 0.0, 0.2, -0.4])
    m = compare_explanations(a, a)
    assert m["ers"] == 1.0 and m["l1_distance"] == 0.0 and m["cosine"] == pytest.approx(1.0)
    assert m["top5_overlap"] == 1.0 and m["top5_tie"] is False


@pytest.mark.parametrize("a, b", [([1.0], [1.0, 2.0]), ([], []), ([np.nan], [1.0]), ([[1.0]], [[1.0]])])
def test_invalid_inputs(a, b):
    with pytest.raises(ERSError):
        compare_explanations(a, b)


def test_tree_shap_repeatability_floor_is_round_off():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(200, 6), columns=list("abcdef"))
    y = ((X["a"] > 0.7) | (X["c"] < 0.1)).astype(int)
    tr = IDSModelTrainer(hyperparameters={"n_estimators": 30, "max_depth": 4, "random_state": 0})
    tr.train(X, y)
    sm = SHAPExplainerManager(tr.model, tr.feature_names_)
    rep = repeatability_report(sm, X.iloc[:15], n_repeats=3)
    summ = rep["summary"].set_index("path")
    assert summ.loc["repeat", "max_abs_diff"] == 0.0
    assert summ.loc["rebuilt", "max_abs_diff"] == 0.0
    assert summ.loc["batch", "max_abs_diff"] < 1e-9
    assert rep["noise_floor_ers"] < 1e-6
    assert set(summ.index) == {"repeat", "batch", "float32", "rebuilt"}
