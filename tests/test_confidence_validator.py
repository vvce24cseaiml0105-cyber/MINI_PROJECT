"""
Unit tests for confidence preservation (research plan, Phase 2).
"""

import numpy as np
import pandas as pd
import pytest

from src.confidence_validator import (
    evaluate_confidence, empty_confidence_fields, build_confidence_profile,
    tolerance_key, validate_tolerances,
)
from src.validation import PerturbationError
from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment

TOLS = (0.01, 0.02, 0.05)


# ---------- evaluate_confidence ----------

def test_small_change_passes_all_tolerances():
    r = evaluate_confidence(1, 1, 0.900, 0.905, TOLS)
    assert r["label_preserved"] is True
    assert r["abs_prob_change"] == pytest.approx(0.005)
    assert all(r[tolerance_key(t)] for t in TOLS)


def test_medium_change_passes_only_loose_tolerance():
    r = evaluate_confidence(0, 0, 0.10, 0.13, TOLS)
    assert r["prob_change"] == pytest.approx(0.03)
    assert r[tolerance_key(0.01)] is False
    assert r[tolerance_key(0.02)] is False
    assert r[tolerance_key(0.05)] is True


def test_change_exactly_at_tolerance_passes():
    # 0.51 - 0.50 is 0.010000000000000009 in floating point
    r = evaluate_confidence(1, 1, 0.50, 0.51, TOLS)
    assert r[tolerance_key(0.01)] is True


def test_signed_change_direction_recorded():
    r = evaluate_confidence(1, 1, 0.95, 0.94, TOLS)
    assert r["prob_change"] == pytest.approx(-0.01)
    assert r["abs_prob_change"] == pytest.approx(0.01)


def test_label_flip_fails_every_tolerance_even_with_tiny_change():
    # Threshold crossing: 0.4999 -> 0.5001 flips the label with |dP| = 0.0002
    r = evaluate_confidence(0, 1, 0.4999, 0.5001, TOLS)
    assert r["label_preserved"] is False
    assert not any(r[tolerance_key(t)] for t in TOLS)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_probability_rejected(p):
    with pytest.raises(PerturbationError):
        evaluate_confidence(1, 1, 0.5, p, TOLS)


@pytest.mark.parametrize("bad", [[0.0], [-0.01], [1.5], [float("nan")], []])
def test_invalid_tolerances_rejected(bad):
    with pytest.raises(PerturbationError):
        validate_tolerances(bad)


def test_tolerances_sorted_and_deduplicated():
    assert validate_tolerances([0.05, 0.01, 0.05]) == [0.01, 0.05]


def test_invalid_candidates_get_none_not_false():
    fields = empty_confidence_fields(TOLS)
    assert fields["label_preserved"] is None
    assert all(fields[tolerance_key(t)] is None for t in TOLS)


# ---------- build_confidence_profile ----------

def _rec(valid, label_kept=None, dp=None, ers=None):
    r = {"is_valid": valid, "ers": ers}
    if valid:
        r.update(evaluate_confidence(1, 1 if label_kept else 0, 0.9, 0.9 + dp, TOLS))
    else:
        r.update(empty_confidence_fields(TOLS))
    return r


def test_profile_denominators_and_ers_on_eligible_only():
    records = [
        _rec(False),                                   # invalid: excluded from every denominator
        _rec(True, label_kept=True, dp=0.005, ers=0.9),
        _rec(True, label_kept=True, dp=0.015, ers=0.8),
        _rec(True, label_kept=True, dp=0.040, ers=0.5),
        _rec(True, label_kept=False, dp=0.001, ers=0.1),  # flipped label: never eligible
    ]
    prof = {row["tolerance"]: row for row in build_confidence_profile(records, TOLS)}

    for row in prof.values():
        assert row["n_valid"] == 4
        assert row["n_label_kept"] == 3

    assert prof[None]["n_eligible"] == 3
    assert prof[0.01]["n_eligible"] == 1
    assert prof[0.02]["n_eligible"] == 2
    assert prof[0.05]["n_eligible"] == 3

    assert prof[0.01]["eligibility_rate"] == pytest.approx(1 / 4)
    assert prof[0.02]["retention_given_label"] == pytest.approx(2 / 3)
    assert prof[0.01]["mean_ers"] == pytest.approx(0.9)
    assert prof[0.01]["std_ers"] is None              # one score: std undefined
    assert prof[0.02]["mean_ers"] == pytest.approx(0.85)


def test_profile_with_no_valid_candidates_is_na():
    prof = build_confidence_profile([_rec(False), _rec(False)], TOLS)
    for row in prof:
        assert row["n_valid"] == 0
        assert row["eligibility_rate"] is None
        assert row["retention_given_label"] is None
        assert row["mean_ers"] is None


def test_looser_tolerance_never_admits_fewer():
    rng = np.random.RandomState(3)
    records = [_rec(True, label_kept=bool(rng.rand() > 0.2), dp=float(rng.uniform(-0.08, 0.08)),
                    ers=float(rng.rand())) for _ in range(200)]
    counts = [row["n_eligible"] for row in build_confidence_profile(records, TOLS)[1:]]
    assert counts == sorted(counts)


# ---------- Integration with PerturbationExperiment ----------

@pytest.fixture(scope="module")
def experiment():
    rng = np.random.RandomState(42)
    n = 150
    df = pd.DataFrame({
        "Destination Port": rng.choice([80, 443, 21, 22], size=n),
        "Flow Duration": rng.exponential(1000, size=n).astype(int),
        "Fwd PSH Flags": rng.choice([0, 1], size=n),
        "Total Fwd Packets": rng.poisson(5, size=n) + 1,
    })
    y = ((df["Destination Port"].isin([21, 22])) | (df["Fwd PSH Flags"] == 1)).astype(int)
    trainer = IDSModelTrainer(hyperparameters={"n_estimators": 20, "max_depth": 3, "random_state": 42})
    trainer.train(df, y)
    shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
    return df, PerturbationExperiment(trainer, shap_mgr, training_df=df)


def test_experiment_records_confidence_fields(experiment):
    df, exp = experiment
    res = exp.run_single_feature_experiment(df.iloc[3], "Flow Duration",
                                            strategy="bounded_numeric", n_candidates=30)
    assert res["confidence_tolerances"] == list(TOLS)
    for r in res["perturbation_records"]:
        assert r["original_proba_attack"] == pytest.approx(res["original_proba_attack"])
        if r["is_valid"]:
            assert r["label_preserved"] == r["prediction_preserved"]
            assert r["abs_prob_change"] == pytest.approx(
                abs(r["perturbed_proba_attack"] - r["original_proba_attack"]))
        else:
            assert r["label_preserved"] is None


def test_confidence_tolerance_filters_qualifying_set(experiment):
    df, exp = experiment
    tol = 0.02
    res = exp.run_single_feature_experiment(df.iloc[3], "Flow Duration", strategy="bounded_numeric",
                                            n_candidates=30, confidence_tolerance=tol)
    key = tolerance_key(tol)
    expected = [r["ers"] for r in res["perturbation_records"] if r["is_valid"] and r[key]]
    assert res["qualifying_count"] == len(expected)
    assert res["ers_scores"] == expected

    row = next(p for p in res["confidence_profile"] if p["tolerance"] == tol)
    assert row["n_eligible"] == res["qualifying_count"]
    assert row["n_valid"] == res["valid_count"]


def test_custom_tolerance_added_to_profile(experiment):
    df, exp = experiment
    res = exp.run_single_feature_experiment(df.iloc[0], "Destination Port", n_candidates=10,
                                            confidence_tolerance=0.1)
    assert 0.1 in res["confidence_tolerances"]
    assert any(r.get(tolerance_key(0.1)) is not None for r in res["perturbation_records"] if r["is_valid"])


# ---------- Log-odds (margin) scale ----------

from src.confidence_validator import margin_tolerance_key, validate_margin_tolerances

MTOLS = (0.1, 0.25, 0.5)


def test_margin_scale_discriminates_when_probability_saturates():
    # margin 9.0 -> 9.4: probability moves ~4e-5 (passes 0.01) but log-odds moves 0.4
    m0, m1 = 9.0, 9.4
    p0, p1 = 1 / (1 + np.exp(-m0)), 1 / (1 + np.exp(-m1))
    r = evaluate_confidence(1, 1, p0, p1, TOLS, original_margin=m0, perturbed_margin=m1,
                            margin_tolerances=MTOLS)
    assert r[tolerance_key(0.01)] is True
    assert r["abs_margin_change"] == pytest.approx(0.4)
    assert r[margin_tolerance_key(0.1)] is False
    assert r[margin_tolerance_key(0.25)] is False
    assert r[margin_tolerance_key(0.5)] is True


def test_margin_fields_none_without_margins():
    r = evaluate_confidence(1, 1, 0.9, 0.9, TOLS, margin_tolerances=MTOLS)
    assert r["margin_change"] is None
    assert all(r[margin_tolerance_key(t)] is None for t in MTOLS)


def test_margin_label_flip_fails():
    r = evaluate_confidence(0, 1, 0.49, 0.51, TOLS, original_margin=-0.04, perturbed_margin=0.04,
                            margin_tolerances=MTOLS)
    assert not any(r[margin_tolerance_key(t)] for t in MTOLS)


def test_margin_tolerances_allow_values_above_one_and_empty():
    assert validate_margin_tolerances([2.0, 0.5]) == [0.5, 2.0]
    assert validate_margin_tolerances([]) == []
    with pytest.raises(PerturbationError):
        validate_margin_tolerances([0.0])
    with pytest.raises(PerturbationError):
        evaluate_confidence(1, 1, 0.5, 0.5, TOLS, original_margin=float("inf"), perturbed_margin=0.0)


def test_profile_has_rows_for_both_scales():
    recs = [{"is_valid": True, "ers": 0.9,
             **evaluate_confidence(1, 1, 0.99, 0.99, TOLS, original_margin=5.0, perturbed_margin=5.2,
                                   margin_tolerances=MTOLS)}]
    prof = build_confidence_profile(recs, TOLS, MTOLS)
    scales = [row["scale"] for row in prof]
    assert scales == [None] + ["probability"] * 3 + ["log-odds"] * 3
    by = {(row["scale"], row["tolerance"]): row for row in prof}
    assert by[("log-odds", 0.1)]["n_eligible"] == 0
    assert by[("log-odds", 0.25)]["n_eligible"] == 1


def test_experiment_margin_filter(experiment):
    df, exp = experiment
    res = exp.run_single_feature_experiment(df.iloc[3], "Flow Duration", strategy="bounded_numeric",
                                            n_candidates=30, confidence_tolerance=0.25,
                                            confidence_scale="log-odds")
    key = margin_tolerance_key(0.25)
    expected = [r["ers"] for r in res["perturbation_records"] if r["is_valid"] and r[key]]
    assert res["ers_scores"] == expected
    for r in res["perturbation_records"]:
        if r["is_valid"]:
            assert r["abs_margin_change"] == pytest.approx(abs(r["perturbed_margin"] - r["original_margin"]))
            assert 1 / (1 + np.exp(-r["perturbed_margin"])) == pytest.approx(r["perturbed_proba_attack"], abs=1e-5)


def test_unknown_scale_rejected(experiment):
    df, exp = experiment
    with pytest.raises(PerturbationError):
        exp.run_single_feature_experiment(df.iloc[0], "Flow Duration", confidence_scale="percent")
