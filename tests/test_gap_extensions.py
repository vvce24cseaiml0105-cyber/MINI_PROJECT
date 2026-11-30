"""Explanation-directed search, LIME / counterfactual explainers and their summaries."""

import numpy as np
import pandas as pd
import pytest

from src.alt_explainers import LimeExplainer, GreedyCounterfactual, counterfactual_agreement
from src.explanation_attack import ExplanationAttack, AttackConfig
from src.gap_analysis import cluster_mean_ci, paired_attack_contrasts, summarise_attacks, summarise_alt
from src.network_constraints import evaluate_rules, STATUS_FAIL
from tests.test_dependency_integration import setup  # noqa: F401  (module fixture)

FEATS = ("Flow Duration", "Init_Win_bytes_forward", "Total Fwd Packets", "Flow Bytes/s")


@pytest.mark.parametrize("mode", ["single", "coupled"])
@pytest.mark.parametrize("policy", ["guided", "random"])
def test_attack_keeps_label_and_confidence(setup, mode, policy):  # noqa: F811
    X, exp = setup
    atk = ExplanationAttack(exp)
    cfg = AttackConfig(features=FEATS, n_steps=4, n_proposals=8, margin_tolerance=0.5, seed=3)
    for i in range(4):
        r = atk.run(X.iloc[i], mode, policy, cfg)
        assert (r["final_margin"] > 0) == (r["original_margin"] > 0)
        assert abs(r["final_margin"] - r["original_margin"]) <= 0.5 + 1e-9
        assert r["queries"] == 32
        assert 0.0 <= r["ers"] <= 1.0
        if mode == "coupled":
            assert r["final_dependency_valid"]


def test_coupled_attack_flows_pass_rules_single_may_not(setup):  # noqa: F811
    X, exp = setup
    atk = ExplanationAttack(exp)
    cfg = AttackConfig(features=("Flow Duration",), n_steps=3, n_proposals=6, seed=1)
    single = atk.run(X.iloc[0], "single", "random", cfg)
    coupled = atk.run(X.iloc[0], "coupled", "random", cfg)
    assert single["steps_accepted"] > 0 and not single["final_dependency_valid"]   # duration alone breaks rates
    assert coupled["final_dependency_valid"]


def test_guided_never_worse_than_start(setup):  # noqa: F811
    X, exp = setup
    r = ExplanationAttack(exp).run(X.iloc[1], "single", "guided",
                                   AttackConfig(features=FEATS, n_steps=5, n_proposals=10, seed=0))
    assert r["ers"] <= 1.0 and (r["steps_accepted"] == 0 or r["ers"] < 1.0)


def test_counterfactual_flips_and_transfers_to_itself(setup):  # noqa: F811
    X, exp = setup
    tr = exp.model_trainer
    cf = GreedyCounterfactual(tr, X, exp.feature_scale_)
    for i in range(5):
        x = X.iloc[i]
        out = cf.explain(x)
        assert out["found"]
        y = int(tr.predict(pd.DataFrame([x]))[0])
        assert int(tr.predict(pd.DataFrame([out["point"]], columns=tr.feature_names_))[0]) != y
        assert cf.transfer_flips(out, x) is True
        assert counterfactual_agreement(out, out) == {"cf_jaccard": 1.0, "cf_same_first": True, "cf_size_diff": 0}


def test_lime_vector_and_seed_determinism(setup):  # noqa: F811
    X, exp = setup
    lime = LimeExplainer(exp.model_trainer, X, num_samples=300)
    a, b = lime.explain(X.iloc[0], seed=5), lime.explain(X.iloc[0], seed=5)
    assert a.shape == (len(exp.feature_names),)
    np.testing.assert_allclose(a, b)
    assert np.abs(a).sum() > 0


def test_cluster_mean_ci_pools_cells_and_resamples_records():
    r = cluster_mean_ci([1, 1, 1, 0], ["a", "a", "a", "b"], n_boot=500, seed=0)
    assert r["mean"] == 0.75 and r["n"] == 4 and r["n_records"] == 2
    assert 0.0 <= r["ci_low"] <= r["mean"] <= r["ci_high"] <= 1.0
    assert cluster_mean_ci([np.nan], ["a"])["mean"] is None


def test_attack_summaries_contrast_signs():
    rows = []
    for rec in range(6):
        for mode in ("single", "coupled"):
            for pol in ("guided", "random"):
                ers = 0.9 - (0.3 if pol == "guided" else 0) - (0.1 if mode == "single" else 0)
                rows.append({"record_pos": rec, "mode": mode, "policy": pol, "margin_tolerance": None,
                             "ers": ers, "cosine": ers, "top5_overlap": ers, "top1_changed": pol == "guided"})
    df = pd.DataFrame(rows)
    c = paired_attack_contrasts(df, n_boot=100)
    opt = c[(c.contrast.str.startswith("optimisation")) & (c.metric == "ers")]
    assert np.allclose(opt["mean"], -0.3)
    con = c[(c.contrast.str.startswith("constraint")) & (c.metric == "ers")]
    assert np.allclose(con["mean"], 0.1)
    s = summarise_attacks(df, n_boot=100)
    assert set(s["constraint"]) == {"label only"}


def test_summarise_alt_matched_difference():
    pairs = pd.DataFrame([{"record_pos": r, "slot": s, "mode": m, "shap_ers": 0.9 if m == "single" else 0.8}
                          for r in range(4) for s in range(2) for m in ("single", "coupled")])
    pairs = pairs[~((pairs.record_pos == 0) & (pairs.slot == 0) & (pairs["mode"] == "coupled"))]  # one unmatched
    noise = pd.DataFrame({"record_pos": range(4), "lime_ers": [0.7] * 4})
    out = summarise_alt(pairs, noise, n_boot=100)
    d = out[(out["mode"] == "coupled - single (matched)") & (out.metric == "shap_ers")].iloc[0]
    assert d["n"] == 7 and np.isclose(d["mean"], -0.1)
    assert out[out["mode"].str.startswith("noise")].iloc[0]["mean"] == 0.7
