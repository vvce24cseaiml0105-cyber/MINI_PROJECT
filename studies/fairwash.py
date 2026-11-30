"""
Biased-background fairwashing of interventional TreeSHAP on network flows (proposal P4; after
Laberge et al., 2022, as reproduced by Mia & Pritom, 2025, on a small non-flow IDS dataset).

Interventional SHAP with background B is the mean of single-reference attributions:
    phi(x; B) = mean_{b in B} phi(x; b).
Precomputing phi(x; b) for a pool of candidate references lets a manipulator choose B (same model,
same flows) to shrink the global importance of a target feature. The detection side follows the
Wald/KS idea: compare the model's outputs on the chosen background with a uniform sample.
"""

from typing import Dict, Sequence

import numpy as np
import pandas as pd
import shap
from scipy.stats import ks_2samp


def per_reference_attributions(xgb_model, X_eval: pd.DataFrame, refs: pd.DataFrame) -> np.ndarray:
    """(n_refs, n_eval, n_features) interventional SHAP of X_eval with each reference alone."""
    out = np.zeros((len(refs), len(X_eval), X_eval.shape[1]))
    for i in range(len(refs)):
        ex = shap.TreeExplainer(xgb_model, data=refs.iloc[[i]], feature_perturbation="interventional",
                                model_output="raw")
        out[i] = np.asarray(ex.shap_values(X_eval, check_additivity=False), dtype=float)
    return out


def biased_background(A: np.ndarray, target: int, size: int) -> list:
    """Greedy choice of `size` references minimising mean_x |mean_{b in B} A[b, x, target]|."""
    a = A[:, :, target]                         # (n_refs, n_eval)
    chosen, S = [], np.zeros(a.shape[1])
    free = np.ones(len(a), bool)
    for k in range(size):
        cand = np.abs((S[None, :] + a) / (k + 1)).mean(axis=1)
        cand[~free] = np.inf
        j = int(np.argmin(cand))
        chosen.append(j)
        free[j] = False
        S += a[j]
    return chosen


def global_importance(A: np.ndarray, background: Sequence[int]) -> np.ndarray:
    return np.abs(A[list(background)].mean(axis=0)).mean(axis=0)


def fairwash_report(xgb_model, A: np.ndarray, refs: pd.DataFrame, names: Sequence[str], size: int,
                    seed: int, target: int = None) -> Dict:
    rng = np.random.RandomState(seed)
    uniform = list(rng.choice(len(refs), size=size, replace=False))
    imp_u = global_importance(A, uniform)
    target = int(np.argmax(imp_u)) if target is None else target
    biased = biased_background(A, target, size)
    imp_b = global_importance(A, biased)
    rank = lambda imp: int((imp > imp[target]).sum()) + 1  # noqa: E731
    top5 = lambda imp: set(np.argsort(-imp)[:5])           # noqa: E731
    out_u = xgb_model.predict(refs.iloc[uniform], output_margin=True)
    out_b = xgb_model.predict(refs.iloc[biased], output_margin=True)
    other = [i for i in range(len(refs)) if i not in set(uniform)]
    out_ref = xgb_model.predict(refs.iloc[rng.choice(other, size=size, replace=False)], output_margin=True)
    return {
        "target_feature": names[target],
        "target_importance_uniform": float(imp_u[target]), "target_importance_biased": float(imp_b[target]),
        "importance_ratio": float(imp_b[target] / imp_u[target]) if imp_u[target] > 0 else None,
        "target_rank_uniform": rank(imp_u), "target_rank_biased": rank(imp_b),
        "top5_overlap_uniform_vs_biased": len(top5(imp_u) & top5(imp_b)) / 5,
        "ks_p_biased_vs_uniform_outputs": float(ks_2samp(out_b, out_ref).pvalue),
        "ks_p_uniform_vs_uniform_outputs": float(ks_2samp(out_u, out_ref).pvalue),
        "attack_share_biased_background": float(np.mean(out_b > 0)),
        "attack_share_uniform_background": float(np.mean(out_u > 0)),
    }
