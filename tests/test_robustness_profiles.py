"""
Tests for batch experiments and robustness profiles (research plan, Phase 4).
"""

import numpy as np
import pandas as pd
import pytest

from src.robustness_profiles import (
    Condition, standard_conditions, eligibility_masks, cell_means, cluster_bootstrap_mean,
    profile, paired_difference, change_size_profile,
)
from src.batch_experiment import BatchConfig, run_batch, select_records
from src.confidence_validator import tolerance_key, margin_tolerance_key
from src.model_training import IDSModelTrainer
from src.explainability import SHAPExplainerManager
from src.perturbation import PerturbationExperiment

E1 = Condition("E1", "single", "basic")
E2 = Condition("E2", "coupled", "enhanced")
E3_m = Condition("E3", "single", "basic", "log-odds", 0.25)


def _row(rec, feat, mode, ers, basic=True, dep=True, label=True, conf_p=True, conf_m=True):
    return {"record_pos": rec, "feature_name": feat, "perturbation_mode": mode, "true_class": "BENIGN",
            "feature_group": "timing", "basic_valid": basic, "dependency_valid": dep if basic else None,
            "label_preserved": label if basic else None, "ers": ers if basic else None,
            tolerance_key(0.01): conf_p if basic else None, margin_tolerance_key(0.25): conf_m if basic else None}


@pytest.fixture
def table():
    rows = [
        # record 0, feature f: single candidates all valid; coupled one fails dependency
        _row(0, "f", "single", 0.9), _row(0, "f", "single", 0.7),
        _row(0, "f", "coupled", 0.6), _row(0, "f", "coupled", 0.2, dep=False),
        # record 1, feature f: one label flip in single; coupled fine
        _row(1, "f", "single", 1.0), _row(1, "f", "single", 0.1, label=False),
        _row(1, "f", "coupled", 0.8),
        # record 1, feature g: single only passes basic; conf filter fails one
        _row(1, "g", "single", 0.5, conf_m=False), _row(1, "g", "single", 0.3),
        _row(1, "g", "coupled", 0.4, basic=False),
    ]
    return pd.DataFrame(rows)


def test_eligibility_masks(table):
    m1 = eligibility_masks(table, E1)
    assert m1["in_mode"].sum() == 6 and m1["eligible"].sum() == 5          # label flip removed
    m2 = eligibility_masks(table, E2)
    assert m2["in_mode"].sum() == 4 and m2["valid"].sum() == 2              # dep fail + basic fail removed
    m3 = eligibility_masks(table, E3_m)
    assert m3["eligible"].sum() == 4                                         # conf_m False removed


def test_cell_means_average_within_cells(table):
    cells = cell_means(table, eligibility_masks(table, E1)["eligible"], "ers").set_index(["record_pos", "feature_name"])
    assert cells.loc[(0, "f"), "value"] == pytest.approx(0.8)
    assert cells.loc[(1, "f"), "value"] == pytest.approx(1.0)
    assert cells.loc[(1, "g"), "value"] == pytest.approx(0.4)


def test_cluster_bootstrap_point_and_interval():
    cells = pd.DataFrame({"record_pos": [0, 0, 1, 2, 3], "value": [1.0, 0.0, 0.5, 0.5, 0.5]})
    mean, lo, hi = cluster_bootstrap_mean(cells, n_boot=500, seed=1)
    assert mean == pytest.approx(0.5)
    assert lo <= mean <= hi
    assert cluster_bootstrap_mean(cells.iloc[:0]) == (None, None, None)
    assert cluster_bootstrap_mean(cells, n_boot=0)[1:] == (None, None)


def test_bootstrap_resamples_records_not_cells():
    # Record 0 has 50 identical cells, record 1 has one: resampling records must give a wide CI
    cells = pd.DataFrame({"record_pos": [0] * 50 + [1], "value": [1.0] * 50 + [0.0]})
    _, lo, hi = cluster_bootstrap_mean(cells, n_boot=2000, seed=0)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(1.0)


def test_profile_counts_and_coverage(table):
    prof = profile(table, [E1, E2], n_boot=200).set_index("condition")
    assert prof.loc["E1", "n_candidates"] == 6 and prof.loc["E1", "n_eligible"] == 5
    assert prof.loc["E1", "eligibility_rate"] == pytest.approx(5 / 6)
    assert prof.loc["E1", "n_cells"] == 3 and prof.loc["E1", "cell_coverage"] == pytest.approx(1.0)
    assert prof.loc["E2", "n_cells_eligible"] == 2                            # cell (1, g) has nothing eligible
    assert prof.loc["E2", "mean_ers"] == pytest.approx((0.6 + 0.8) / 2)


def test_profile_by_group(table):
    prof = profile(table, [E1], by=["feature_name"], n_boot=100)
    assert set(prof["feature_name"]) == {"f", "g"}


def test_paired_difference_uses_matched_cells_only(table):
    res = paired_difference(table, E1, E2, n_boot=200)
    assert res["n_cells_matched"] == 2                                       # (0,f) and (1,f)
    # E1 cells (0,f)=0.8, (1,f)=1.0 ; E2 cells (0,f)=0.6, (1,f)=0.8 -> diff -0.2 each
    assert res["mean_diff_b_minus_a"] == pytest.approx(-0.2)
    assert res["mean_a_unpaired"] == pytest.approx((0.8 + 1.0 + 0.4) / 3)    # includes (1,g)
    assert res["mean_a_matched"] == pytest.approx(0.9)


def test_standard_conditions_cover_e1_to_e4():
    names = [c.name for c in standard_conditions()]
    assert names.count("E1") == 1 and names.count("E2") == 1
    assert names.count("E3") == names.count("E4") == 6


def test_select_records_balanced_and_masked():
    y = pd.Series(["BENIGN"] * 10 + ["FTP"] * 3 + ["SSH"] * 5)
    sel = select_records(y, per_class=4, random_seed=0)
    assert sel["true_class"].value_counts().to_dict() == {"BENIGN": 4, "FTP": 3, "SSH": 4}
    mask = np.ones(len(y), bool); mask[10:13] = False
    sel = select_records(y, per_class=4, random_seed=0, eligible_mask=mask)
    assert "FTP" not in set(sel["true_class"])


# ---------- end to end on a small rule-consistent dataset ----------

def test_run_batch_end_to_end():
    from tests.test_dependency_integration import _flows
    X, y = _flows(n=80, seed=3)
    tr = IDSModelTrainer(hyperparameters={"n_estimators": 15, "max_depth": 3, "random_state": 0})
    tr.train(X, y)
    exp = PerturbationExperiment(tr, SHAPExplainerManager(tr.model, tr.feature_names_), X)
    y_raw = pd.Series(np.where(y == 1, "FTP-Patator", "BENIGN"))
    cfg = BatchConfig(features=("Flow Duration", "Destination Port"), records_per_class=3, n_candidates=4)
    out = run_batch(exp, X, y_raw, cfg)

    n_records = out["record_pos"].nunique()
    assert n_records == 6
    # every (record, feature) cell has the same number of candidates in both modes
    # (<= 4: a feature with fewer distinct training values yields fewer candidates)
    counts = out.groupby(["record_pos", "feature_name", "perturbation_mode"]).size().unstack()
    assert (counts["single"] == counts["coupled"]).all() and (counts.max(axis=None) <= 4)
    # both modes see identical candidate values
    piv = out.pivot_table(index=["record_pos", "feature_name", "candidate_idx"], columns="perturbation_mode",
                          values="perturbed_value", aggfunc="first")
    assert (piv["single"] == piv["coupled"]).all()
    prof = profile(out, n_boot=50).set_index("label")
    e1 = prof[prof["condition"] == "E1"].iloc[0]
    e2 = prof[prof["condition"] == "E2"].iloc[0]
    assert e2["n_valid"] >= e1["n_valid"] * 0.5      # coupled duration changes pass enhanced checks
    assert "perturbed_shap_vec" not in out.columns


def _size_table(offset, n_rec=40, seed=0):
    """ERS = 1 - 0.02*size (+offset for coupled); coupled candidates are larger on average."""
    rng = np.random.RandomState(seed)
    rows = []
    for r in range(n_rec):
        for mode, sizes in (("single", rng.choice([1, 2, 3], 6)), ("coupled", rng.choice([2, 3, 4, 5], 6))):
            for s in sizes:
                row = _row(r, "f", mode, 1 - 0.02 * s + (offset if mode == "coupled" else 0.0))
                row["input_change_norm"] = float(s)
                rows.append(row)
    return pd.DataFrame(rows)


def test_change_size_adjustment_removes_pure_size_effect():
    bins, summ = change_size_profile(_size_table(0.0), E1, E2, n_bins=5, n_boot=200)
    assert summ["unadjusted_diff_b_minus_a"] < -0.02          # raw comparison looks like a coupled penalty
    assert summ["adjusted_diff_b_minus_a"] == pytest.approx(0.0, abs=1e-12)
    assert summ["n_bins_used"] >= 1
    assert (bins["n_a"] + bins["n_b"]).sum() == 40 * 12


def test_change_size_adjustment_recovers_true_offset():
    _, summ = change_size_profile(_size_table(-0.05), E1, E2, n_bins=5, n_boot=300)
    assert summ["adjusted_diff_b_minus_a"] == pytest.approx(-0.05, abs=1e-12)
    assert summ["ci_low"] <= -0.05 <= summ["ci_high"]


def test_change_size_profile_empty_and_no_boot():
    df = _size_table(0.0)
    df["label_preserved"] = False
    bins, summ = change_size_profile(df, E1, E2)
    assert bins.empty and summ["adjusted_diff_b_minus_a"] is None
    _, summ = change_size_profile(_size_table(-0.05), E1, E2, n_boot=0)
    assert summ["ci_low"] is None and summ["adjusted_diff_b_minus_a"] == pytest.approx(-0.05)
