"""
Statistical analysis routines for XAI-IDS:
- Cliff's delta non-parametric effect size
- Mann-Whitney U test (independent groups)
- Wilcoxon signed-rank test (paired observations)
- Holm-Bonferroni multi-test correction
- Record-level aggregation to prevent pseudoreplication
"""

from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
from scipy import stats
import pandas as pd


def compute_cliffs_delta(x: Union[List[float], np.ndarray], y: Union[List[float], np.ndarray]) -> Dict[str, Any]:
    """
    Calculates Cliff's delta (d), a non-parametric effect size metric quantifying
    the degree of dominance of values in one distribution over another.

    Formula:
        d = sum(sign(x_i - y_j)) / (m * n)
        where sign(u) = 1 if u > 0, -1 if u < 0, 0 if u == 0.

    Interpretation thresholds (Romano et al., 2006):
        |d| < 0.147: Negligible
        0.147 <= |d| < 0.33: Small
        0.33 <= |d| < 0.474: Medium
        |d| >= 0.474: Large
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    m = len(x_arr)
    n = len(y_arr)

    if m == 0 or n == 0:
        return {
            "cliffs_delta": None,
            "magnitude": "Undefined (empty sample)",
            "m": m,
            "n": n,
        }

    # Vectorized pairwise sign computation
    diff = x_arr[:, np.newaxis] - y_arr[np.newaxis, :]
    delta = float(np.sum(np.sign(diff)) / (m * n))

    abs_d = abs(delta)
    if abs_d < 0.147:
        magnitude = "Negligible"
    elif abs_d < 0.33:
        magnitude = "Small"
    elif abs_d < 0.474:
        magnitude = "Medium"
    else:
        magnitude = "Large"

    return {
        "cliffs_delta": round(delta, 4),
        "abs_cliffs_delta": round(abs_d, 4),
        "magnitude": magnitude,
        "m": m,
        "n": n,
        "interpretation": f"Cliff's delta d = {delta:.4f} ({magnitude} effect size).",
    }


def perform_mann_whitney_u_test(
    group1: Union[List[float], np.ndarray],
    group2: Union[List[float], np.ndarray],
    group1_name: str = "Group 1",
    group2_name: str = "Group 2",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Runs the two-sided Mann-Whitney U test for two independent groups.
    Computes Cliff's delta effect size and provides an academic interpretation.
    """
    g1 = np.asarray(group1, dtype=float)
    g2 = np.asarray(group2, dtype=float)

    if len(g1) < 2 or len(g2) < 2:
        return {
            "test_name": "Mann-Whitney U Test",
            "is_valid": False,
            "reason": "Insufficient observations (each group must have at least 2 samples).",
            "group1_name": group1_name,
            "group2_name": group2_name,
            "n1": len(g1),
            "n2": len(g2),
        }

    u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    effect = compute_cliffs_delta(g1, g2)
    is_sig = bool(p_val < alpha)

    interp = (
        f"The difference between {group1_name} (median={np.median(g1):.3f}) and "
        f"{group2_name} (median={np.median(g2):.3f}) is "
        f"{'statistically significant' if is_sig else 'not statistically significant'} "
        f"(U = {u_stat:.2f}, p = {p_val:.4e}, alpha = {alpha}). "
        f"Effect size is {effect['magnitude']} (Cliff's delta = {effect['cliffs_delta']})."
    )

    return {
        "test_name": "Mann-Whitney U Test (Independent Groups)",
        "is_valid": True,
        "group1_name": group1_name,
        "group2_name": group2_name,
        "n1": len(g1),
        "n2": len(g2),
        "u_statistic": float(u_stat),
        "p_value": float(p_val),
        "alpha": alpha,
        "is_significant": is_sig,
        "cliffs_delta": effect["cliffs_delta"],
        "effect_magnitude": effect["magnitude"],
        "interpretation": interp,
        "limitation": (
            "Assumes independent observations. Does not imply causal difference in explanation mechanisms."
        ),
    }


def perform_wilcoxon_signed_rank_test(
    paired_before: Union[List[float], np.ndarray],
    paired_after: Union[List[float], np.ndarray],
    condition1_name: str = "Condition A",
    condition2_name: str = "Condition B",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Runs the two-sided Wilcoxon signed-rank test for paired observations.
    """
    b1 = np.asarray(paired_before, dtype=float)
    b2 = np.asarray(paired_after, dtype=float)

    if len(b1) != len(b2):
        return {
            "test_name": "Wilcoxon Signed-Rank Test",
            "is_valid": False,
            "reason": f"Sample size mismatch for paired test: len(A)={len(b1)}, len(B)={len(b2)}",
        }

    diffs = b1 - b2
    non_zero_diffs = diffs[diffs != 0]

    if len(non_zero_diffs) < 3:
        return {
            "test_name": "Wilcoxon Signed-Rank Test",
            "is_valid": False,
            "reason": "Insufficient non-zero paired differences (need at least 3 non-identical pairs).",
            "n_pairs": len(b1),
        }

    try:
        w_stat, p_val = stats.wilcoxon(b1, b2, alternative="two-sided")
    except Exception as e:
        return {
            "test_name": "Wilcoxon Signed-Rank Test",
            "is_valid": False,
            "reason": f"Wilcoxon computation error: {str(e)}",
        }

    is_sig = bool(p_val < alpha)
    interp = (
        f"Paired comparison between {condition1_name} and {condition2_name} yields "
        f"W = {w_stat:.2f}, p = {p_val:.4e}. The difference is "
        f"{'statistically significant' if is_sig else 'not statistically significant'} at alpha={alpha}."
    )

    return {
        "test_name": "Wilcoxon Signed-Rank Test (Paired)",
        "is_valid": True,
        "condition1_name": condition1_name,
        "condition2_name": condition2_name,
        "n_pairs": len(b1),
        "w_statistic": float(w_stat),
        "p_value": float(p_val),
        "alpha": alpha,
        "is_significant": is_sig,
        "interpretation": interp,
        "limitation": "Applies strictly to matched pairs. Zero differences are handled by Pratt/Wilcoxon convention.",
    }


def apply_holm_bonferroni_correction(test_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Applies Holm-Bonferroni step-down procedure to adjust p-values
    for multiple hypothesis tests, controlling family-wise error rate (FWER).
    """
    valid_tests = [t for t in test_results if t.get("is_valid", False) and "p_value" in t]
    if not valid_tests:
        return test_results

    m = len(valid_tests)
    # Sort by raw p-value ascending
    sorted_tests = sorted(valid_tests, key=lambda x: x["p_value"])

    for rank, t in enumerate(sorted_tests):
        raw_p = t["p_value"]
        multiplier = m - rank
        adj_p = min(1.0, raw_p * multiplier)
        t["adjusted_p_value_holm"] = float(adj_p)
        t["is_significant_holm"] = bool(adj_p < t.get("alpha", 0.05))

    return test_results


def aggregate_by_source_record(
    perturbation_records: List[Dict[str, Any]],
    record_id_col: str = "sample_idx",
    score_col: str = "ers",
) -> pd.DataFrame:
    """
    Aggregates multiple perturbations per original network-flow sample into
    a single mean/median score per source instance.
    This resolves the pseudoreplication limitation noted in research methodology.
    """
    df = pd.DataFrame(perturbation_records)
    if df.empty or record_id_col not in df.columns or score_col not in df.columns:
        return pd.DataFrame()

    valid_df = df[df[score_col].notna()]
    if valid_df.empty:
        return pd.DataFrame()

    agg_df = valid_df.groupby(record_id_col).agg(
        mean_ers=(score_col, "mean"),
        median_ers=(score_col, "median"),
        std_ers=(score_col, "std"),
        perturbation_count=(score_col, "count"),
    ).reset_index()

    return agg_df
