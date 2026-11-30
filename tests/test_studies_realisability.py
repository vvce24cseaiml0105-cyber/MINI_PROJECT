"""Packet-level realisability checks and repair (proposal P1)."""

import numpy as np
import pandas as pd
import pytest

from studies.realisability import block_status, introduced, repair, std_bounds
from tests.test_dependency_integration import _flows


def _sample_std_range(n, lo, hi, mean, trials=4000, seed=0):
    """Empirical std range of random sequences with min lo, max hi and the given mean (rejection-free)."""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(trials):
        inner = rng.uniform(lo, hi, size=n - 2)
        inner += (mean * n - lo - hi - inner.sum()) / (n - 2)
        if inner.min() >= lo and inner.max() <= hi:
            out.append(np.std(np.r_[lo, hi, inner], ddof=1))
    return min(out), max(out)


def test_bounds_contain_random_sequences():
    s_lo, s_hi, ok = std_bounds(10, 50.0, 0.0, 100.0)
    emp_lo, emp_hi = _sample_std_range(10, 0.0, 100.0, 50.0)
    assert ok and s_lo <= emp_lo + 1e-9 and emp_hi <= s_hi + 1e-9


def test_bounds_exact_cases():
    s_lo, s_hi, ok = std_bounds(2, 5.0, 0.0, 10.0)            # two values: exactly {0, 10}
    assert ok and s_lo == pytest.approx(np.std([0, 10], ddof=1)) and s_hi == pytest.approx(s_lo)
    _, _, ok = std_bounds(3, 20.0, 0.0, 10.0)                 # mean above max: impossible
    assert not ok
    s_lo, s_hi, ok = std_bounds(1, 7.0, 7.0, 7.0)
    assert ok and s_lo == 0 and s_hi == 0


def test_bound_repair_fixes_impossible_mean():
    # two fwd packets must have mean (min + max) / 2; a coupled byte change breaks that
    X, _ = _flows(n=5)
    Y = X.copy()
    Y["Total Fwd Packets"] = 2.0
    Y["Fwd Packet Length Min"], Y["Fwd Packet Length Max"] = 0.0, 100.0
    Y["Fwd Packet Length Mean"] = 80.0
    assert not block_status(Y)["fwd_len"].any()
    R = repair(Y)
    assert block_status(R)["fwd_len"].all()
    assert np.allclose((R["Fwd Packet Length Min"] + R["Fwd Packet Length Max"]) / 2, 80.0)


def test_real_like_flows_are_realisable_and_breaking_std_is_detected():
    X, _ = _flows(n=20)                       # synthetic rule-consistent flows (not all blocks realisable)
    assert block_status(X)["fwd_len"].all()
    assert not introduced(X, X).any().any()   # nothing is "introduced" by an unchanged flow
    Y = X.copy()
    Y["Fwd Packet Length Std"] = Y["Fwd Packet Length Max"] * 10 + 100       # far above any achievable std
    intro = introduced(X, Y)
    assert intro["fwd_len"].all() and not intro.drop(columns="fwd_len").any().any()
    R = repair(Y)
    assert block_status(R)["fwd_len"].all()
    assert not introduced(X, R).any().any()   # repair never makes another block unrealisable
    assert np.allclose(R["Packet Length Variance"], R["Packet Length Std"] ** 2)
