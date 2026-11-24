"""
Robustness profiles across dependency and confidence conditions (research plan, Phase 4).

Input: the per-candidate table from batch_experiment.run_batch.

Conditions (research plan section 04; "label retained" in all of them):
    E1  single-feature perturbation, basic checks,     no confidence filter
    E2  coupled perturbation,        enhanced checks,  no confidence filter
    E3  single-feature perturbation, basic checks,     confidence filter
    E4  coupled perturbation,        enhanced checks,  confidence filter
E3/E4 are evaluated at every tolerance on both scales (probability, log-odds).

Statistical unit
----------------
Candidates from the same record are not independent. Metrics are first averaged within
each (record, feature) cell; summaries average those cells; 95% intervals come from a
cluster bootstrap that resamples RECORDS (each resampled record brings all its cells).
Eligibility is reported with explicit denominators next to every robustness value, and
coverage (share of cells with at least one eligible candidate) shows how much of the
data a condition can describe at all.

Paired comparisons use only cells eligible under BOTH conditions, so a difference cannot
come from the conditions describing different records/features (selection effect); the
unpaired means are reported alongside so the selection effect itself is visible.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import CONFIDENCE_TOLERANCES, MARGIN_TOLERANCES
from src.confidence_validator import tolerance_key, margin_tolerance_key, SCALE_PROBABILITY, SCALE_MARGIN
from src.perturbation import MODE_SINGLE, MODE_COUPLED, DEPENDENCY_BASIC, DEPENDENCY_ENHANCED

CELL = ["record_pos", "feature_name"]


@dataclass(frozen=True)
class Condition:
    name: str
    mode: str
    dependency_level: str
    scale: Optional[str] = None        # None = no confidence filter (label only)
    tolerance: Optional[float] = None

    @property
    def label(self) -> str:
        conf = "label only" if self.scale is None else (
            f"|dP| <= {self.tolerance:g}" if self.scale == SCALE_PROBABILITY else f"|dLogOdds| <= {self.tolerance:g}")
        return f"{self.name}: {self.mode}, {self.dependency_level}, {conf}"


def standard_conditions(prob_tols: Sequence[float] = CONFIDENCE_TOLERANCES,
                        margin_tols: Sequence[float] = MARGIN_TOLERANCES) -> List[Condition]:
    out = [Condition("E1", MODE_SINGLE, DEPENDENCY_BASIC), Condition("E2", MODE_COUPLED, DEPENDENCY_ENHANCED)]
    for name, mode, level in (("E3", MODE_SINGLE, DEPENDENCY_BASIC), ("E4", MODE_COUPLED, DEPENDENCY_ENHANCED)):
        out += [Condition(name, mode, level, SCALE_PROBABILITY, t) for t in prob_tols]
        out += [Condition(name, mode, level, SCALE_MARGIN, t) for t in margin_tols]
    return out


def _bool(s: pd.Series) -> np.ndarray:
    return s.fillna(False).astype(bool).to_numpy()


def eligibility_masks(df: pd.DataFrame, cond: Condition) -> Dict[str, np.ndarray]:
    """Boolean masks over df rows: in_mode, valid, label_kept, eligible."""
    in_mode = (df["perturbation_mode"] == cond.mode).to_numpy()
    valid = _bool(df["basic_valid"])
    if cond.dependency_level == DEPENDENCY_ENHANCED:
        valid = valid & _bool(df["dependency_valid"])
    label = valid & _bool(df["label_preserved"])
    if cond.scale is None:
        conf = label
    else:
        key = tolerance_key(cond.tolerance) if cond.scale == SCALE_PROBABILITY else margin_tolerance_key(cond.tolerance)
        if key not in df.columns:
            raise KeyError(f"Column '{key}' not in batch results; rerun with that tolerance.")
        conf = label & _bool(df[key])
    return {"in_mode": in_mode, "valid": in_mode & valid, "label_kept": in_mode & label, "eligible": in_mode & conf}


def cell_means(df: pd.DataFrame, eligible: np.ndarray, metric: str) -> pd.DataFrame:
    """Mean of `metric` over eligible candidates within each (record, feature) cell."""
    sub = df.loc[eligible, CELL + [metric]].dropna(subset=[metric])
    return sub.groupby(CELL, as_index=False)[metric].mean().rename(columns={metric: "value"})


def cluster_bootstrap_mean(cells: pd.DataFrame, value_col: str = "value", n_boot: int = 2000,
                           seed: int = 0, ci: float = 0.95) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Mean over cells with a percentile CI from resampling records. (None, None, None) if empty."""
    if cells.empty:
        return None, None, None
    g = cells.groupby("record_pos")[value_col].agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    point = float(sums.sum() / counts.sum())
    if len(g) < 2 or n_boot <= 0:
        return point, None, None
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(g), size=(n_boot, len(g)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, float(lo), float(hi)


def profile(df: pd.DataFrame, conditions: Optional[Iterable[Condition]] = None, metric: str = "ers",
            by: Optional[Sequence[str]] = None, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    One row per condition (and per group in `by`, e.g. ["true_class"] or ["feature_group"]).
    Columns: explicit counts and denominators, coverage, and the record-level metric summary.
    """
    conditions = list(conditions) if conditions is not None else standard_conditions()
    groups = [((), df)] if not by else list(df.groupby(list(by)))
    rows = []
    for key, gdf in groups:
        key = key if isinstance(key, tuple) else (key,)
        n_cells_total = gdf.loc[:, CELL].drop_duplicates().shape[0]
        for cond in conditions:
            m = eligibility_masks(gdf, cond)
            cells = cell_means(gdf, m["eligible"], metric)
            mean, lo, hi = cluster_bootstrap_mean(cells, n_boot=n_boot, seed=seed)
            n_att = int(m["in_mode"].sum())
            row = {
                **({c: k for c, k in zip(by, key)} if by else {}),
                "condition": cond.name, "mode": cond.mode, "dependency_level": cond.dependency_level,
                "scale": cond.scale, "tolerance": cond.tolerance, "label": cond.label,
                "n_candidates": n_att,
                "n_valid": int(m["valid"].sum()),
                "n_label_kept": int(m["label_kept"].sum()),
                "n_eligible": int(m["eligible"].sum()),
                "eligibility_rate": (int(m["eligible"].sum()) / n_att) if n_att else None,
                "n_cells": n_cells_total,
                "n_cells_eligible": int(len(cells)),
                "cell_coverage": (len(cells) / n_cells_total) if n_cells_total else None,
                "n_records_eligible": int(cells["record_pos"].nunique()) if len(cells) else 0,
                f"mean_{metric}": mean, "ci_low": lo, "ci_high": hi,
                f"median_cell_{metric}": float(cells["value"].median()) if len(cells) else None,
            }
            rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(df: pd.DataFrame, a: Condition, b: Condition, metric: str = "ers",
                      n_boot: int = 2000, seed: int = 0) -> Dict:
    """
    Mean of (b - a) over cells eligible under both conditions, with a record-cluster
    bootstrap CI. Also returns each condition's unpaired mean, to expose selection effects.
    """
    ca = cell_means(df, eligibility_masks(df, a)["eligible"], metric)
    cb = cell_means(df, eligibility_masks(df, b)["eligible"], metric)
    both = ca.merge(cb, on=CELL, suffixes=("_a", "_b"))
    both["value"] = both["value_b"] - both["value_a"]
    diff, lo, hi = cluster_bootstrap_mean(both, n_boot=n_boot, seed=seed)
    ma, _, _ = cluster_bootstrap_mean(ca, n_boot=0) if len(ca) else (None, None, None)
    mb, _, _ = cluster_bootstrap_mean(cb, n_boot=0) if len(cb) else (None, None, None)
    return {
        "a": a.label, "b": b.label, "metric": metric,
        "n_cells_a": int(len(ca)), "n_cells_b": int(len(cb)), "n_cells_matched": int(len(both)),
        "n_records_matched": int(both["record_pos"].nunique()) if len(both) else 0,
        "mean_a_matched": float(both["value_a"].mean()) if len(both) else None,
        "mean_b_matched": float(both["value_b"].mean()) if len(both) else None,
        "mean_diff_b_minus_a": diff, "ci_low": lo, "ci_high": hi,
        "mean_a_unpaired": ma, "mean_b_unpaired": mb,
    }
