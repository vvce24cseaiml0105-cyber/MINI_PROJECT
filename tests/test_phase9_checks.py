"""Tests for the Phase 9 analysis helpers (margin-tolerance checks, result tables)."""

import numpy as np
import pandas as pd
import pytest

from experiments.check_margin_tolerances import admitted_shares, mechanical_link
from experiments.build_results_tables import _md, _rng, _signs


def _cands():
    rng = np.random.RandomState(0)
    n = 200
    phi0 = rng.randn(n, 6)
    dphi = rng.randn(n, 6) * rng.rand(n, 1)
    l1 = np.abs(dphi).sum(axis=1)
    dmargin = np.abs(dphi.sum(axis=1))                       # additivity: |dmargin| <= ||dphi||_1
    ers = 1 - l1 / (np.abs(phi0).sum(axis=1) + np.abs(phi0 + dphi).sum(axis=1))
    return pd.DataFrame({
        "perturbation_mode": ["single"] * 100 + ["coupled"] * 100,
        "basic_valid": True, "dependency_valid": [True] * 150 + [False] * 50,
        "label_preserved": [True] * 180 + [False] * 20,
        "abs_margin_change": dmargin, "l1_distance": l1, "ers": ers,
    })


def test_mechanical_link_respects_additivity_bound():
    link = mechanical_link(_cands())
    assert link["n"] == 180
    assert link["max_ratio_dmargin_over_l1"] <= 1.0 + 1e-12
    assert link["spearman_abs_dmargin_vs_l1"] > 0


def test_admitted_shares_counts_only_valid_label_kept():
    s = admitted_shares(_cands()).set_index("mode")
    assert s.loc["single", "n_label_kept"] == 100
    assert s.loc["coupled", "n_label_kept"] == 50            # dependency failures and label flips excluded
    assert 0 <= s.loc["coupled", "share_le_0.1"] <= s.loc["coupled", "share_le_0.5"] <= 1


def test_table_helpers():
    assert _md(pd.DataFrame({"a": ["|x| <= 1"]})).splitlines()[-1] == "| \\|x\\| <= 1 |"
    assert _rng(0.5, 0.4, 0.6) == "0.5000 [0.4000, 0.6000]"
    assert _rng(float("nan"), None, None) == "N/A"
    r = pd.Series({"n_seeds": 5, "mean_of_seeds": -0.1, "n_seeds_ci_below_0": 4, "n_seeds_ci_above_0": 0})
    assert _signs(r) == "4/5 < 0"
