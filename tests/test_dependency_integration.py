"""
Integration of network dependency validation with PerturbationExperiment
(basic vs enhanced dependency levels on the same candidate pool).
"""

import numpy as np
import pandas as pd
import pytest

from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment, DEPENDENCY_BASIC, DEPENDENCY_ENHANCED
from src.network_constraints import evaluate_rules, STATUS_FAIL
from src.validation import PerturbationError
from tests.test_network_constraints import consistent_flow


def _flows(n=120, seed=0):
    """Rule-consistent flows: vary port, duration (rates recomputed) and window size."""
    rng = np.random.RandomState(seed)
    base = consistent_flow()
    rows = []
    for _ in range(n):
        f = base.copy()
        f["Destination Port"] = float(rng.choice([21, 22, 80, 443]))
        dur = float(rng.randint(200_000, 5_000_000))
        f["Flow Duration"] = dur
        sec = dur / 1e6
        f["Flow Bytes/s"] = (f["Total Length of Fwd Packets"] + f["Total Length of Bwd Packets"]) / sec
        f["Flow Packets/s"] = (f["Total Fwd Packets"] + f["Total Backward Packets"]) / sec
        f["Fwd Packets/s"] = f["Total Fwd Packets"] / sec
        f["Bwd Packets/s"] = f["Total Backward Packets"] / sec
        f["Init_Win_bytes_forward"] = float(rng.choice([29200, 8192, 65535]))
        rows.append(f)
    X = pd.DataFrame(rows).reset_index(drop=True)
    y = (X["Destination Port"].isin([21, 22]) & (X["Init_Win_bytes_forward"] != 8192)).astype(int)
    return X, y


@pytest.fixture(scope="module")
def setup():
    X, y = _flows()
    assert not (evaluate_rules(X) == STATUS_FAIL).any().any(), "fixture flows must be rule-consistent"
    tr = IDSModelTrainer(hyperparameters={"n_estimators": 20, "max_depth": 3, "random_state": 0})
    tr.train(X, y)
    sm = SHAPExplainerManager(tr.model, tr.feature_names_)
    return X, PerturbationExperiment(tr, sm, training_df=X)


def _run(exp, X, feature, level, **kw):
    return exp.run_single_feature_experiment(X.iloc[0], feature, n_candidates=12, random_seed=1,
                                             dependency_level=level, **kw)


def test_duration_alone_rejected_only_at_enhanced(setup):
    X, exp = setup
    basic = _run(exp, X, "Flow Duration", DEPENDENCY_BASIC)
    enh = _run(exp, X, "Flow Duration", DEPENDENCY_ENHANCED)

    assert basic["valid_count"] == basic["basic_valid_count"] > 0
    assert enh["valid_count"] == 0
    assert enh["dependency_failed_count"] == enh["basic_valid_count"]
    assert enh["dependency_pass_rate"] == 0.0
    assert {"R1", "R2", "R3", "R4"} <= set(enh["dependency_rule_counts"])
    assert enh["mean_ers"] is None              # nothing eligible: N/A, not 0
    assert enh["preservation_rate"] is None
    for r in enh["perturbation_records"]:
        if r["basic_valid"]:
            assert r["invalid_reason"].startswith("Dependency violation")


def test_independent_feature_valid_at_both_levels(setup):
    X, exp = setup
    basic = _run(exp, X, "Destination Port", DEPENDENCY_BASIC)
    enh = _run(exp, X, "Destination Port", DEPENDENCY_ENHANCED)
    assert enh["dependency_failed_count"] == 0
    assert enh["valid_count"] == basic["valid_count"]
    assert enh["ers_scores"] == basic["ers_scores"]


def test_same_candidates_and_scores_at_both_levels(setup):
    """Matched design: the level only changes is_valid, never the candidates or their scores."""
    X, exp = setup
    basic = _run(exp, X, "Flow Duration", DEPENDENCY_BASIC)
    enh = _run(exp, X, "Flow Duration", DEPENDENCY_ENHANCED)
    assert len(basic["perturbation_records"]) == len(enh["perturbation_records"])
    for a, b in zip(basic["perturbation_records"], enh["perturbation_records"]):
        assert a["perturbed_value"] == b["perturbed_value"]
        assert a["ers"] == b["ers"]
        assert a["dependency_valid"] == b["dependency_valid"]   # logged at both levels
        assert a["perturbed_margin"] == b["perturbed_margin"]


def test_records_carry_feature_group_and_baseline_violations(setup):
    X, exp = setup
    res = _run(exp, X, "Flow Duration", DEPENDENCY_BASIC)
    assert res["feature_group"] == "timing"
    assert res["baseline_rule_violations"] == []
    assert all(r["feature_group"] == "timing" for r in res["perturbation_records"])


def test_basic_invalid_candidates_skip_dependency_check(setup):
    X, exp = setup
    impossible = {"destination_port": {"type": "integer", "min": 1, "max": 0}}
    exp2 = PerturbationExperiment(exp.model_trainer, exp.shap_manager, X, feature_constraints=impossible)
    res = exp2.run_single_feature_experiment(X.iloc[0], "Destination Port", n_candidates=5,
                                             dependency_level=DEPENDENCY_ENHANCED)
    assert res["basic_valid_count"] == 0
    assert res["dependency_pass_rate"] is None
    assert all(r["dependency_valid"] is None for r in res["perturbation_records"])


def test_unknown_dependency_level_rejected(setup):
    X, exp = setup
    with pytest.raises(PerturbationError):
        _run(exp, X, "Flow Duration", "strict")


# ---------- coupled (dependency-preserving) perturbation ----------

from src.perturbation import MODE_SINGLE, MODE_COUPLED


def test_coupled_duration_passes_enhanced_checks(setup):
    X, exp = setup
    single = _run(exp, X, "Flow Duration", DEPENDENCY_ENHANCED, perturbation_mode=MODE_SINGLE)
    coupled = _run(exp, X, "Flow Duration", DEPENDENCY_ENHANCED, perturbation_mode=MODE_COUPLED)
    assert single["valid_count"] == 0
    assert coupled["valid_count"] == coupled["basic_valid_count"] > 0
    assert coupled["perturbation_mode"] == MODE_COUPLED
    for r in coupled["perturbation_records"]:
        if r["basic_valid"]:
            assert r["n_coupled_changes"] == 4          # the four rate features
            assert r["coupled_feasible"] is True


def test_coupled_and_single_share_target_values(setup):
    """Matched design: both modes draw the same candidate values for the target feature."""
    X, exp = setup
    single = _run(exp, X, "Total Fwd Packets", DEPENDENCY_BASIC, perturbation_mode=MODE_SINGLE)
    coupled = _run(exp, X, "Total Fwd Packets", DEPENDENCY_BASIC, perturbation_mode=MODE_COUPLED)
    assert [r["perturbed_value"] for r in single["perturbation_records"]] == \
           [r["perturbed_value"] for r in coupled["perturbation_records"]]


def test_input_change_norm_larger_for_coupled(setup):
    X, exp = setup
    single = _run(exp, X, "Flow Duration", DEPENDENCY_BASIC, perturbation_mode=MODE_SINGLE)
    coupled = _run(exp, X, "Flow Duration", DEPENDENCY_BASIC, perturbation_mode=MODE_COUPLED)
    for a, b in zip(single["perturbation_records"], coupled["perturbation_records"]):
        if a["basic_valid"] and a["perturbed_value"] != a["original_value"]:
            assert b["input_change_norm"] >= a["input_change_norm"] > 0


def test_unknown_mode_rejected(setup):
    X, exp = setup
    with pytest.raises(PerturbationError):
        _run(exp, X, "Flow Duration", DEPENDENCY_BASIC, perturbation_mode="joint")
