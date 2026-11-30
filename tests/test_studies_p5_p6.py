"""Query repair (P5) and rule mining / transfer (P6)."""

import numpy as np
import pandas as pd

from src.network_constraints import RULES, STATUS_FAIL, evaluate_rules
from studies.query_repair import project_valid
from studies.realisability import block_status
from studies.rule_mining import evaluate_mined, mine_rules, rediscovered, transfer_table
from tests.test_dependency_integration import _flows


def _hybrids(X, seed=0):
    rng = np.random.RandomState(seed)
    mix = X.to_numpy().copy()
    donor = X.to_numpy()[rng.randint(len(X), size=len(X))]
    m = rng.rand(*mix.shape) < 0.5
    mix[m] = donor[m] * rng.uniform(0.5, 1.5, size=m.sum())         # LIME-like: mixed and rescaled
    return pd.DataFrame(mix, columns=X.columns)


def test_projection_makes_hybrids_valid():
    X, _ = _flows(n=80)
    H = _hybrids(X)
    assert (evaluate_rules(H) == STATUS_FAIL).any(axis=1).mean() > 0.5
    P = project_valid(H)
    assert (evaluate_rules(P) == STATUS_FAIL).any(axis=1).mean() <= 0.05
    for blk in ("fwd_len", "bwd_len", "fwd_iat", "bwd_iat"):
        assert block_status(P)[blk].mean() >= 0.95


def test_projection_keeps_valid_flows_rule_valid():
    X, _ = _flows(n=40)
    P = project_valid(X)
    assert not (evaluate_rules(P) == STATUS_FAIL).to_numpy().any()
    for c in ("Total Fwd Packets", "Total Length of Fwd Packets", "Flow Duration", "Destination Port"):
        assert np.allclose(P[c], X[c])


def test_mining_rediscovers_identities_and_transfers():
    rng = np.random.RandomState(0)
    n = 400
    F = rng.randint(1, 50, n).astype(float)
    fmin = rng.randint(0, 60, n).astype(float)
    fmax = fmin + rng.randint(0, 1400, n)
    fmean = fmin + rng.uniform(0, 1, n) * (fmax - fmin)
    std = rng.uniform(0, 300, n)
    X = pd.DataFrame({"Total Fwd Packets": F, "Fwd Packet Length Min": fmin, "Fwd Packet Length Max": fmax,
                      "Fwd Packet Length Mean": fmean, "Total Length of Fwd Packets": fmean * F,
                      "Packet Length Std": std, "Packet Length Variance": std ** 2})
    mined = mine_rules(X, support=0.999, min_active=0.05)
    r = rediscovered(mined)
    assert r["S4 fwd mean * fwd packets == fwd bytes"]
    assert r["S1 fwd min <= fwd mean"] or r["S1 fwd mean <= fwd max"]
    ev = evaluate_mined(mined, X)
    assert (ev["violation_rate"] <= 1e-3).all()


def test_transfer_table_shape():
    X, _ = _flows(n=30)
    t = transfer_table({"toy": X})
    assert len(t) == len(RULES) and set(t.columns) >= {"rule", "violation_rate", "applicable"}
