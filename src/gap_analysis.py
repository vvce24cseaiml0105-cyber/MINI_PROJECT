"""
Summaries for the gap-extension experiments (explanation-directed search and other
explanation paradigms). The record is the unit of resampling throughout: every interval is a
95 % percentile cluster bootstrap over records, as in robustness_profiles.
"""

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


def cluster_mean_ci(values: Sequence[float], groups: Sequence, n_boot: int = 2000, seed: int = 0,
                    ci: float = 0.95) -> Dict[str, Optional[float]]:
    """Pooled mean of `values` with a bootstrap over `groups` (records). NaN values are dropped."""
    v = pd.Series(np.asarray(values, dtype=float))
    g = pd.Series(np.asarray(groups))
    keep = v.notna().to_numpy()
    v, g = v[keep].to_numpy(), g[keep].to_numpy()
    if not len(v):
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_records": 0}
    codes, uniq = pd.factorize(g)
    sums = np.bincount(codes, weights=v, minlength=len(uniq))
    cnts = np.bincount(codes, minlength=len(uniq)).astype(float)
    mean = float(sums.sum() / cnts.sum())
    lo = hi = None
    if len(uniq) > 1 and n_boot:
        rng = np.random.RandomState(seed)
        idx = rng.randint(0, len(uniq), size=(n_boot, len(uniq)))
        boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
        a = (1 - ci) / 2
        lo, hi = float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "n": int(len(v)), "n_records": int(len(uniq))}


ATTACK_METRICS = ("ers", "cosine", "top5_overlap", "top1_changed", "input_change_norm",
                  "n_features_changed", "final_dependency_valid", "steps_accepted")


def _tol_label(t) -> str:
    return "label only" if t is None or (isinstance(t, float) and np.isnan(t)) else f"|dLogOdds| <= {t:g}"


def summarise_attacks(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per (constraint, mode, policy, metric)."""
    d = df.assign(constraint=df["margin_tolerance"].map(_tol_label))
    rows = []
    for (c, mode, pol), g in d.groupby(["constraint", "mode", "policy"], sort=False):
        for m in ATTACK_METRICS:
            if m in g:
                r = cluster_mean_ci(g[m].astype(float), g["record_pos"], n_boot, seed)
                rows.append({"constraint": c, "mode": mode, "policy": pol, "metric": m, **r})
    return pd.DataFrame(rows)


def paired_attack_contrasts(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                            metrics: Iterable[str] = ("ers", "cosine", "top5_overlap", "top1_changed")) -> pd.DataFrame:
    """Per-record paired differences:
        optimisation effect   guided - random, within a mode
        constraint effect     coupled - single, within a policy
    """
    d = df.assign(constraint=df["margin_tolerance"].map(_tol_label))
    key = ["constraint", "record_pos"]
    rows = []
    for m in metrics:
        w = d.assign(**{m: d[m].astype(float)}).pivot_table(index=key, columns=["mode", "policy"], values=m,
                                                           aggfunc="first", dropna=False)
        w.columns = [f"{a}|{b}" for a, b in w.columns]
        w = w.reset_index()
        pairs = [("optimisation (guided - random)", f"{mo}|guided", f"{mo}|random", mo) for mo in ("single", "coupled")]
        pairs += [("constraint (coupled - single)", f"coupled|{p}", f"single|{p}", p) for p in ("guided", "random")]
        for c, g in w.groupby("constraint", sort=False):
            for name, b, a, within in pairs:
                if a in g and b in g:
                    diff = g[b].astype(float) - g[a].astype(float)
                    r = cluster_mean_ci(diff, g["record_pos"], n_boot, seed)
                    rows.append({"constraint": c, "contrast": name, "within": within, "metric": m, **r})
    return pd.DataFrame(rows)


ALT_METRICS = ("shap_ers", "shap_cosine", "shap_top5", "lime_ers", "lime_cosine", "lime_top5",
               "lime_crn_ers", "lime_crn_cosine", "lime_crn_top5", "cf_jaccard", "cf_same_first", "cf_transfer_valid")


def summarise_alt(pairs: pd.DataFrame, noise: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for mode, g in pairs.groupby("mode", sort=False):
        for m in ALT_METRICS:
            if m in g:
                rows.append({"mode": mode, "metric": m,
                             **cluster_mean_ci(g[m].astype(float), g["record_pos"], n_boot, seed)})
    for m in ("lime_ers", "lime_cosine", "lime_top5"):
        if m in noise:
            rows.append({"mode": "noise floor (same input, new seed)", "metric": m,
                         **cluster_mean_ci(noise[m].astype(float), noise["record_pos"], n_boot, seed)})
    # matched slots: coupled - single where both are eligible
    present = [m for m in ALT_METRICS if m in pairs]
    w = pairs.assign(**{m: pairs[m].astype(float) for m in present}).pivot_table(
        index=["record_pos", "slot"], columns="mode", values=present, aggfunc="first", dropna=False)
    for m in ALT_METRICS:
        if (m, "single") in w and (m, "coupled") in w:
            diff = (w[(m, "coupled")].astype(float) - w[(m, "single")].astype(float))
            r = cluster_mean_ci(diff.to_numpy(), w.index.get_level_values("record_pos"), n_boot, seed)
            rows.append({"mode": "coupled - single (matched)", "metric": m, **r})
    return pd.DataFrame(rows)
