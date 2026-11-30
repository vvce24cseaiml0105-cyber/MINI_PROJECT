"""Model-family construction, group-level metrics and candidate generation for proposal P2."""

import numpy as np
import pandas as pd
import pytest

from src.model_instability import (FamilyConfig, TreeFamily, build_family, correlation_groups, group_matrix,
                                   pair_metrics, concentration, _maxmin_select)
from src.network_constraints import evaluate_rules, STATUS_FAIL
from src.perturbation import PerturbationExperiment
from tests.test_dependency_integration import _flows


def _toy(n=400, seed=0):
    rng = np.random.RandomState(seed)
    a = rng.normal(size=n)
    X = pd.DataFrame({"a": a, "a_copy": a * 2 + 1, "b": rng.normal(size=n), "c": rng.normal(size=n),
                      "const": np.ones(n)})
    y = pd.Series(((a + 0.5 * X["b"]) > 0).astype(int))
    return X, y


@pytest.fixture(scope="module")
def toy_families():
    X, y = _toy()
    cfg = FamilyConfig(k=3, m_candidates=6)
    fams = {n: build_family(n, X.iloc[:300], y.iloc[:300], X.iloc[300:], y.iloc[300:], seed=1, cfg=cfg)
            for n in ("xgb", "xgb_seedavg", "xgb_diverse", "rf")}
    return X, y, fams


def test_averaged_shap_is_exact_for_averaged_margin(toy_families):
    X, _, fams = toy_families
    for name in ("xgb", "xgb_seedavg", "xgb_diverse"):
        fam = fams[name]
        phi = fam.shap(X.iloc[:50])
        ev = np.mean([float(np.ravel(e.expected_value)[-1]) for e in fam._explainers])
        assert np.allclose(fam.score(X.iloc[:50]), ev + phi.sum(axis=1), atol=1e-3), name


def test_rf_shap_sums_to_probability(toy_families):
    X, _, fams = toy_families
    fam = fams["rf"]
    phi = fam.shap(X.iloc[:50])
    ev = float(np.ravel(fam._explainers[0].expected_value)[-1])
    assert np.allclose(fam.score(X.iloc[:50]), ev + phi.sum(axis=1), atol=1e-6)


def test_family_sizes(toy_families):
    _, _, fams = toy_families
    assert len(fams["xgb"].models) == 1 and len(fams["xgb_seedavg"].models) == 3
    assert 1 <= len(fams["xgb_diverse"].models) <= 3
    assert fams["xgb_diverse"].selection_["n_within_tolerance"] >= len(fams["xgb_diverse"].models)


def test_correlation_groups():
    X, _ = _toy()
    g = correlation_groups(X, 0.9)
    assert g["a"] == g["a_copy"]
    assert g["a"] != g["b"] and g["b"] != g["c"]
    assert g["const"].startswith("const:")


def test_within_group_redistribution_is_invisible_at_group_level():
    names = ["a", "a_copy", "b"]
    G, _ = group_matrix(names, {"a": "g1", "a_copy": "g1", "b": "g2"})
    a = np.array([[1.0, 0.0, 0.5]])
    b = np.array([[0.0, 1.0, 0.5]])            # all of a's credit moved to its correlated copy
    m = pair_metrics(a, b, G, G).iloc[0]
    assert m["ers"] < 0.5
    assert m["ers_corrgroup"] == pytest.approx(1.0)
    assert m["within_group_share"] == pytest.approx(1.0)


def test_concentration():
    G, _ = group_matrix(["x", "y", "z"], {"x": "g", "y": "g", "z": "h"})
    assert concentration(np.array([[1.0, 0.0, 3.0]]), G) == pytest.approx(1.0)
    assert concentration(np.array([[1.0, 1.0, 3.0]]), G) == pytest.approx(0.5)


def test_maxmin_select_distinct_and_starts_at_best():
    V = np.array([[1, 0], [0.99, 0.01], [0, 1], [0.7, 0.7]])
    sel = _maxmin_select(V, 3)
    assert sel[0] == 0 and len(set(sel)) == 3 and 2 in sel


def test_generated_coupled_candidates_pass_rules():
    from experiments.run_model_instability import generate_candidates, _Names
    X, y = _flows(n=60)
    exp = PerturbationExperiment(_Names(X.columns), None, X)
    chosen = pd.DataFrame({"record_pos": [0, 1, 2], "true_class": ["BENIGN"] * 3})
    P, M = generate_candidates(exp, X, chosen, ("Flow Duration", "Total Fwd Packets"), 3, seed=0)
    assert len(P) == len(M) and set(M["mode"]) <= {"single", "coupled"}
    coupled = P[(M["mode"] == "coupled").to_numpy()]
    assert len(coupled) > 0
    assert not (evaluate_rules(coupled) == STATUS_FAIL).to_numpy().any()
