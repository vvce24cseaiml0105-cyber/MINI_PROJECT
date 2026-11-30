"""
Explanation defences for proposal P3.

Training-time
    train_augmented_xgb   XGBoost trained on the original data plus dependency-consistent (coupled)
                          perturbations of training flows, each labelled with its source flow's label
    (seed averaging is src/model_instability.build_family("xgb_seedavg"))

Monitoring (score: higher = more suspicious; threshold chosen on clean flows)
    ExplanationMonitor    mean distance from a flow's L1-normalised SHAP vector to its k nearest
                          training explanations of the same predicted class
    InputMonitor          the same in a log-scaled, standardised input space (baseline)

Explainer-side
    group-level attributions: SHAP summed within semantic feature groups (studies.attack_engine
    objective "ers_group"; group matrix from src/model_instability.group_matrix)
"""

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from src.coupled_perturbation import coupled_perturb
from src.explanation_attack import CONTROLLABLE_FEATURES
from src.model_instability import TreeFamily, _xgb
from src.network_constraints import STATUS_FAIL, evaluate_rules
from src.validation import validate_feature_value_constraint


def coupled_augmentation(X: pd.DataFrame, y: pd.Series, constraints, fraction: float = 0.5, seed: int = 0,
                         features: Sequence[str] = CONTROLLABLE_FEATURES) -> pd.DataFrame:
    """Dependency-consistent perturbed copies of a random `fraction` of training flows (label kept)."""
    rng = np.random.RandomState(seed)
    feats = [f for f in features if f in X.columns]
    pools = {f: np.unique(X[f].dropna().to_numpy(dtype=float)) for f in feats}
    idx = rng.choice(len(X), size=int(fraction * len(X)), replace=False)
    rows, labels, src = [], [], []
    for i in idx:
        x = X.iloc[i].astype(float)
        f = feats[rng.randint(len(feats))]
        v = float(pools[f][rng.randint(len(pools[f]))])
        if v == float(x[f]) or not validate_feature_value_constraint(f, v, constraints)[0]:
            continue
        cp = coupled_perturb(x, f, v)
        if cp.feasible:
            rows.append(cp.record[X.columns].astype(float))
            labels.append(int(y.iloc[i]))
            src.append(i)
    A = pd.DataFrame(rows).reset_index(drop=True)
    if len(A):
        # keep only augmentations that introduce no rule failure relative to their source flow
        st = (evaluate_rules(A) == STATUS_FAIL).to_numpy()
        base = (evaluate_rules(X.iloc[src].reset_index(drop=True)) == STATUS_FAIL).to_numpy()
        keep = ~(st & ~base).any(axis=1)
        A, labels = A[keep].reset_index(drop=True), list(np.asarray(labels)[keep])
    A["__label__"] = labels
    return A


def train_augmented_xgb(X_fit: pd.DataFrame, y_fit: pd.Series, constraints, seed: int,
                        fraction: float = 0.5) -> TreeFamily:
    A = coupled_augmentation(X_fit, y_fit, constraints, fraction, seed)
    XA = pd.concat([X_fit, A.drop(columns="__label__")], ignore_index=True)
    yA = pd.concat([y_fit.reset_index(drop=True), A["__label__"].astype(int)], ignore_index=True)
    fam = TreeFamily("xgb_aug", [_xgb(seed).fit(XA, yA)], list(X_fit.columns), "xgb")
    fam.augmentation_ = {"n_original": len(X_fit), "n_augmented": int(len(A)),
                         "attack_share_augmented": float(np.mean(A["__label__"])) if len(A) else None}
    return fam


def _normalise(phi: np.ndarray) -> np.ndarray:
    return phi / np.maximum(np.abs(phi).sum(axis=1, keepdims=True), 1e-12)


class _KnnByClass:
    def __init__(self, k: int = 10):
        self.k = k
        self.nn = {}

    def fit(self, Z: np.ndarray, labels: np.ndarray):
        for c in np.unique(labels):
            Zc = Z[labels == c]
            self.nn[int(c)] = NearestNeighbors(n_neighbors=min(self.k, len(Zc))).fit(Zc)
        return self

    def score(self, Z: np.ndarray, labels: np.ndarray) -> np.ndarray:
        out = np.zeros(len(Z))
        for c, nn in self.nn.items():
            m = labels == c
            if m.any():
                out[m] = nn.kneighbors(Z[m])[0].mean(axis=1)
        return out


class ExplanationMonitor:
    """kNN atypicality of the (L1-normalised) explanation among training explanations of the same class."""

    def __init__(self, model, k: int = 10):
        self.model, self.knn = model, _KnnByClass(k)

    def fit(self, X_ref: pd.DataFrame):
        self.knn.fit(_normalise(self.model.shap(X_ref)), np.asarray(self.model.predict(X_ref)))
        return self

    def __call__(self, X: pd.DataFrame, phi: Optional[np.ndarray] = None) -> np.ndarray:
        phi = self.model.shap(X) if phi is None else phi
        return self.knn.score(_normalise(phi), np.asarray(self.model.predict(X)))


class InputMonitor:
    """kNN atypicality of the flow itself (signed log1p, standardised on reference flows)."""

    def __init__(self, model, k: int = 10):
        self.model, self.knn = model, _KnnByClass(k)

    def _t(self, X: pd.DataFrame) -> np.ndarray:
        Z = np.sign(X.to_numpy(dtype=float)) * np.log1p(np.abs(X.to_numpy(dtype=float)))
        return (Z - self.mu) / self.sd

    def fit(self, X_ref: pd.DataFrame):
        Z = np.sign(X_ref.to_numpy(dtype=float)) * np.log1p(np.abs(X_ref.to_numpy(dtype=float)))
        self.mu, self.sd = Z.mean(axis=0), np.where(Z.std(axis=0) > 0, Z.std(axis=0), 1.0)
        self.knn.fit(self._t(X_ref), np.asarray(self.model.predict(X_ref)))
        return self

    def __call__(self, X: pd.DataFrame, phi: Optional[np.ndarray] = None) -> np.ndarray:
        return self.knn.score(self._t(X), np.asarray(self.model.predict(X)))


def auc(positive: Sequence[float], negative: Sequence[float]) -> Optional[float]:
    p, n = np.asarray(positive, float), np.asarray(negative, float)
    if not len(p) or not len(n):
        return None
    return float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
