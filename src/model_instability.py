"""
Model-induced vs input-induced explanation instability (proposal P2).

Question: is part of the SHAP-similarity drop under dependency-consistent perturbation an
artefact of the detector (first-mover bias in gradient boosting: Caraker et al., 2026,
arXiv:2603.22346) rather than a property of the traffic?

Model families, all tree ensembles explained with exact TreeSHAP:
    xgb          one XGBoost (the project's detector)
    xgb_seedavg  K XGBoost models differing only in random seed; margins averaged
    xgb_diverse  DASH-style: M XGBoost models with random hyperparameters (low column
                 subsampling), keep those near the best validation loss, pick K by greedy
                 max-min diversity of their importance vectors; margins averaged
    rf           Random Forest (parallel, not sequential, tree building); P(attack)

TreeSHAP is linear in the trees, so the SHAP values of an averaged ensemble are exactly the
average of its members' SHAP values: every family is one model with exact attributions.

Measurements
    noise floor         similarity between explanations of the SAME clean flow by two
                        independently trained instances of a family (only the training
                        randomness differs) - the model-induced part
    perturbation effect similarity between a flow's explanation and that of its perturbed
                        version, single vs coupled perturbation, per family
    group level         the same similarities after summing SHAP within feature groups
                        (semantic groups and |Spearman| >= 0.9 correlation groups); if
                        instability is redistribution inside correlated groups, group-level
                        similarity is much higher than feature-level similarity
    within-group share  fraction of the L1 explanation change that cancels inside groups
    concentration       per correlated group, share of the group's mean |SHAP| taken by its
                        top feature (first-mover bias concentrates importance)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier

from src.config import DEFAULT_XGB_PARAMS
from src.network_constraints import feature_group
from src.robustness_metrics import compare_explanations

FAMILIES = ("xgb", "xgb_seedavg", "xgb_diverse", "rf")


# --------------------------------------------------------------------------- models
class TreeFamily:
    """One or more tree models whose outputs (margin for XGBoost, P(attack) for RF) are averaged."""

    def __init__(self, name: str, models: Sequence, feature_names: Sequence[str], kind: str):
        if kind not in ("xgb", "rf"):
            raise ValueError(kind)
        self.name, self.models, self.kind = name, list(models), kind
        self.feature_names = list(feature_names)
        self._explainers = [shap.TreeExplainer(m) for m in self.models]

    def _X(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.feature_names]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Averaged log-odds (xgb) or P(attack) (rf)."""
        X = self._X(X)
        if self.kind == "xgb":
            return np.mean([m.predict(X, output_margin=True) for m in self.models], axis=0).astype(float)
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0).astype(float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        s = self.score(X)
        return (s > 0).astype(int) if self.kind == "xgb" else (s > 0.5).astype(int)

    def shap(self, X: pd.DataFrame) -> np.ndarray:
        X = self._X(X)
        out = np.zeros((len(X), len(self.feature_names)))
        for ex in self._explainers:
            raw = ex.shap_values(X, check_additivity=False)
            if isinstance(raw, list):
                raw = raw[1]
            raw = np.asarray(raw, dtype=float)
            if raw.ndim == 3:
                raw = raw[:, :, 1]
            out += raw
        return out / len(self._explainers)


def _xgb(seed: int, **overrides) -> xgb.XGBClassifier:
    p = {**DEFAULT_XGB_PARAMS, "random_state": seed, "n_jobs": 4}
    p.update(overrides)
    return xgb.XGBClassifier(**p)


def _logloss(y, p) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _maxmin_select(vectors: np.ndarray, k: int) -> List[int]:
    """Greedy max-min diversity on cosine distance, starting from index 0 (the best model)."""
    V = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    chosen = [0]
    while len(chosen) < min(k, len(V)):
        d = 1 - V @ V[chosen].T                      # distance to each chosen model
        score = d.min(axis=1)
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return chosen


@dataclass
class FamilyConfig:
    k: int = 10                       # members of seedavg / diverse ensembles
    m_candidates: int = 30            # diverse: models trained before selection
    loss_tolerance: float = 0.10      # diverse: keep models within (1 + tol) * best val loss (+0.002)
    rf_trees: int = 100
    rf_depth: int = 12


def build_family(name: str, X_fit: pd.DataFrame, y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
                 seed: int, cfg: FamilyConfig = FamilyConfig()) -> TreeFamily:
    names = list(X_fit.columns)
    if name == "xgb":
        return TreeFamily(name, [_xgb(seed).fit(X_fit, y_fit)], names, "xgb")
    if name == "xgb_seedavg":
        return TreeFamily(name, [_xgb(seed * 1000 + i).fit(X_fit, y_fit) for i in range(cfg.k)], names, "xgb")
    if name == "rf":
        rf = RandomForestClassifier(n_estimators=cfg.rf_trees, max_depth=cfg.rf_depth, min_samples_leaf=2,
                                    n_jobs=4, random_state=seed).fit(X_fit, y_fit)
        return TreeFamily(name, [rf], names, "rf")
    if name == "xgb_diverse":
        rng = np.random.RandomState(seed)
        cands, losses = [], []
        for i in range(cfg.m_candidates):
            hp = dict(max_depth=int(rng.randint(3, 9)), learning_rate=float(rng.uniform(0.05, 0.3)),
                      n_estimators=int(rng.randint(100, 301)), subsample=float(rng.uniform(0.5, 1.0)),
                      colsample_bytree=float(rng.uniform(0.1, 0.5)))
            m = _xgb(seed * 1000 + 500 + i, **hp).fit(X_fit, y_fit)
            cands.append(m)
            losses.append(_logloss(np.asarray(y_val), m.predict_proba(X_val)[:, 1]))
        order = np.argsort(losses, kind="stable")
        best = losses[order[0]]
        keep = [j for j in order if losses[j] <= best * (1 + cfg.loss_tolerance) + 0.002]
        sample = X_val.sample(min(len(X_val), 500), random_state=seed)
        imp = np.array([np.abs(TreeFamily("_", [cands[j]], names, "xgb").shap(sample)).mean(axis=0) for j in keep])
        sel = [keep[i] for i in _maxmin_select(imp, cfg.k)]
        fam = TreeFamily(name, [cands[j] for j in sel], names, "xgb")
        fam.selection_ = {"n_candidates": cfg.m_candidates, "n_within_tolerance": len(keep),
                          "n_selected": len(sel), "best_val_logloss": best}
        return fam
    raise ValueError(f"Unknown family '{name}'")


# --------------------------------------------------------------------------- feature groups
def semantic_groups(feature_names: Sequence[str]) -> Dict[str, str]:
    return {f: feature_group(f) for f in feature_names}


def correlation_groups(X: pd.DataFrame, threshold: float = 0.9) -> Dict[str, str]:
    """Complete-linkage clusters on 1 - |Spearman rho|: every pair in a group has |rho| >= threshold.
    Constant columns form singleton groups."""
    cols = list(X.columns)
    var = X.std(ddof=0) > 0
    live = [c for c in cols if var[c]]
    out = {c: f"const:{c}" for c in cols if not var[c]}
    if len(live) == 1:
        out[live[0]] = "corr0"
    elif live:
        rho = X[live].rank().corr().abs().fillna(0.0).to_numpy(copy=True)
        np.fill_diagonal(rho, 1.0)
        dist = np.clip(1 - rho, 0, None)
        Z = linkage(squareform(dist, checks=False), method="complete")
        lab = fcluster(Z, t=1 - threshold, criterion="distance")
        out.update({c: f"corr{l}" for c, l in zip(live, lab)})
    return {c: out[c] for c in cols}


def group_matrix(feature_names: Sequence[str], groups: Dict[str, str]):
    """(n_features, n_groups) 0/1 matrix and group labels."""
    labels = sorted(set(groups[f] for f in feature_names))
    idx = {g: i for i, g in enumerate(labels)}
    G = np.zeros((len(feature_names), len(labels)))
    for j, f in enumerate(feature_names):
        G[j, idx[groups[f]]] = 1.0
    return G, labels


def pair_metrics(A: np.ndarray, B: np.ndarray, G_sem: np.ndarray, G_cor: np.ndarray) -> pd.DataFrame:
    """Row-wise similarity of attribution matrices A and B at feature and group level."""
    rows = []
    for a, b in zip(A, B):
        f = compare_explanations(a, b)
        s = compare_explanations(a @ G_sem, b @ G_sem)
        c = compare_explanations(a @ G_cor, b @ G_cor)
        d = b - a
        tot = float(np.abs(d).sum())
        net = float(np.abs(d @ G_cor).sum())
        rows.append({"ers": f["ers"], "cosine": f["cosine"], "top5_overlap": f["top5_overlap"],
                     "ers_semantic": s["ers"], "ers_corrgroup": c["ers"],
                     "within_group_share": (tot - net) / tot if tot > 0 else np.nan})
    return pd.DataFrame(rows)


def concentration(phi: np.ndarray, G: np.ndarray) -> float:
    """Mean over groups with >= 2 features and non-zero importance of max(I_j)/sum(I_j), I = mean |SHAP|."""
    imp = np.abs(phi).mean(axis=0)
    vals = []
    for g in range(G.shape[1]):
        members = np.flatnonzero(G[:, g])
        if len(members) >= 2 and imp[members].sum() > 0:
            vals.append(imp[members].max() / imp[members].sum())
    return float(np.mean(vals)) if vals else float("nan")
