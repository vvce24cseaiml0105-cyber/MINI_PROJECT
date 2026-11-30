"""Attack engine (P4), defences (P3) and fairwashing for the new studies."""

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_CONSTRAINTS
from src.model_instability import build_family
from src.network_constraints import STATUS_FAIL, evaluate_rules
from studies.attack_engine import POLICIES, AttackEngine, AttackSpec
from studies.defences import ExplanationMonitor, InputMonitor, auc, coupled_augmentation
from studies.fairwash import biased_background, global_importance
from tests.test_dependency_integration import _flows

FEATS = ("Flow Duration", "Init_Win_bytes_forward", "Total Fwd Packets", "Total Length of Fwd Packets")


@pytest.fixture(scope="module")
def flows_model():
    X, y = _flows(n=200)
    m = build_family("xgb", X, y, X, y, seed=1)
    return X, y, m


@pytest.mark.parametrize("policy", POLICIES)
def test_attack_respects_constraints_and_budget(flows_model, policy):
    X, y, m = flows_model
    eng = AttackEngine(m, X, FEATURE_CONSTRAINTS, list(X.columns), features=FEATS)
    for i in range(3):
        r = eng.run(X.iloc[i], AttackSpec(policy, 48, "coupled", 0.5, seed=i))
        assert r["queries"] == 48
        xf = pd.DataFrame([r["_final_x"]])
        assert int(m.predict(xf)[0]) == int(m.predict(X.iloc[[i]])[0])
        assert abs(r["final_margin_change"]) <= 0.5 + 1e-9
        pre = (evaluate_rules(X.iloc[[i]]) == STATUS_FAIL).to_numpy()
        assert not ((evaluate_rules(xf) == STATUS_FAIL).to_numpy() & ~pre).any()
        assert 0.0 <= r["ers"] <= 1.0


def test_greedy_not_worse_than_start_and_adaptive_respects_monitor(flows_model):
    X, y, m = flows_model
    mon = ExplanationMonitor(m, k=5).fit(X)
    thr = float(np.quantile(mon(X), 0.9))
    eng = AttackEngine(m, X, FEATURE_CONSTRAINTS, list(X.columns), features=FEATS, monitor=mon, monitor_threshold=thr)
    for i in range(3):
        r = eng.run(X.iloc[i], AttackSpec("greedy", 48, "coupled", None, seed=i))
        if r["ers"] < 1.0:      # moved: the final flow must be below the monitor threshold
            assert mon(pd.DataFrame([r["_final_x"]]), r["_phi"][None, :])[0] <= thr + 1e-12


def test_monitors_and_auc(flows_model):
    X, y, m = flows_model
    s = InputMonitor(m, k=5).fit(X.iloc[:150])(X.iloc[150:])
    assert s.shape == (50,) and np.all(s >= 0)
    assert auc([2, 3, 4], [0, 1]) == 1.0 and auc([], [1]) is None


def test_coupled_augmentation_is_rule_valid(flows_model):
    X, y, _ = flows_model
    A = coupled_augmentation(X, y, FEATURE_CONSTRAINTS, fraction=0.5, seed=0)
    assert len(A) > 0 and set(A["__label__"].unique()) <= {0, 1}
    flows = A.drop(columns="__label__")
    assert not (evaluate_rules(flows) == STATUS_FAIL).to_numpy().any()


def test_biased_background_lowers_target_importance():
    rng = np.random.RandomState(0)
    A = rng.normal(size=(60, 30, 4))
    A[:, :, 0] += rng.normal(1.0, 1.0, size=(60, 1))        # references differ in how much they credit feature 0
    uniform = list(range(20))
    biased = biased_background(A, target=0, size=20)
    assert len(set(biased)) == 20
    assert global_importance(A, biased)[0] < global_importance(A, uniform)[0]
