"""
Unit tests for non-parametric statistical analysis in XAI-IDS:
- Cliff's delta computation and effect size bounds
- Mann-Whitney U test
- Wilcoxon signed-rank test
- Holm-Bonferroni correction
- Record-level aggregation
"""

import pytest
import numpy as np
import pandas as pd

from src.statistics_analysis import (
    compute_cliffs_delta,
    perform_mann_whitney_u_test,
    perform_wilcoxon_signed_rank_test,
    apply_holm_bonferroni_correction,
    aggregate_by_source_record,
)


def test_cliffs_delta_identical_distributions():
    x = [0.5, 0.6, 0.7, 0.8]
    y = [0.5, 0.6, 0.7, 0.8]
    res = compute_cliffs_delta(x, y)
    assert res["cliffs_delta"] == 0.0
    assert res["magnitude"] == "Negligible"


def test_cliffs_delta_complete_dominance():
    x = [0.9, 0.95, 0.98, 1.0]
    y = [0.1, 0.2, 0.3, 0.4]
    res = compute_cliffs_delta(x, y)
    assert res["cliffs_delta"] == 1.0
    assert res["magnitude"] == "Large"

    # Reverse direction
    res_rev = compute_cliffs_delta(y, x)
    assert res_rev["cliffs_delta"] == -1.0
    assert res_rev["magnitude"] == "Large"


def test_mann_whitney_u_test():
    x = [0.85, 0.88, 0.90, 0.92, 0.95, 0.89, 0.91]
    y = [0.45, 0.50, 0.52, 0.48, 0.55, 0.51, 0.49]

    out = perform_mann_whitney_u_test(x, y, "Feature_A", "Feature_B", alpha=0.05)
    assert out["is_valid"] is True
    assert out["is_significant"] is True
    assert out["p_value"] < 0.05
    assert out["cliffs_delta"] == 1.0


def test_wilcoxon_signed_rank_test():
    before = [0.8, 0.85, 0.9, 0.75, 0.82, 0.88]
    after = [0.6, 0.65, 0.7, 0.55, 0.62, 0.68]

    out = perform_wilcoxon_signed_rank_test(before, after, "Condition_1", "Condition_2", alpha=0.05)
    assert out["is_valid"] is True
    assert out["is_significant"] is True
    assert out["p_value"] < 0.05


def test_holm_bonferroni_correction():
    test_results = [
        {"test_name": "T1", "is_valid": True, "p_value": 0.005, "alpha": 0.05},
        {"test_name": "T2", "is_valid": True, "p_value": 0.03, "alpha": 0.05},
        {"test_name": "T3", "is_valid": True, "p_value": 0.15, "alpha": 0.05},
    ]

    corrected = apply_holm_bonferroni_correction(test_results)
    # Ranked:
    # Rank 0 (T1, p=0.005): adj_p = 0.005 * 3 = 0.015 (significant)
    # Rank 1 (T2, p=0.03): adj_p = 0.03 * 2 = 0.06 (not significant at alpha=0.05)
    # Rank 2 (T3, p=0.15): adj_p = 0.15 * 1 = 0.15 (not significant)
    t1 = next(t for t in corrected if t["test_name"] == "T1")
    t2 = next(t for t in corrected if t["test_name"] == "T2")

    assert t1["adjusted_p_value_holm"] == pytest.approx(0.015)
    assert t1["is_significant_holm"] is True
    assert t2["adjusted_p_value_holm"] == pytest.approx(0.06)
    assert t2["is_significant_holm"] is False


def test_aggregate_by_source_record():
    records = [
        {"sample_idx": 0, "ers": 0.90},
        {"sample_idx": 0, "ers": 0.80},
        {"sample_idx": 1, "ers": 0.60},
        {"sample_idx": 1, "ers": 0.70},
    ]
    agg_df = aggregate_by_source_record(records)
    assert len(agg_df) == 2
    assert agg_df.loc[agg_df["sample_idx"] == 0, "mean_ers"].iloc[0] == pytest.approx(0.85)
    assert agg_df.loc[agg_df["sample_idx"] == 1, "mean_ers"].iloc[0] == pytest.approx(0.65)
