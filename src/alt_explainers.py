"""
Explanation paradigms other than SHAP (gap 3 of AL-Essa et al., 2026: extend the robustness
analysis "to further explanation paradigms, including surrogate models and counterfactual
explanations").

LimeExplainer
    Local surrogate (LIME tabular, linear model on perturbed samples). Output: one weight per
    model feature for the attack class, so it can be compared with the same similarity
    measures as SHAP. LIME is stochastic, so its noise floor (two runs, same input, different
    seeds) is measured and reported next to every perturbation result.

GreedyCounterfactual
    Deterministic counterfactual: take the nearest training flow the model labels with the
    other class (L1 distance in training-std units), then copy its feature values into the
    query one at a time, each time picking the feature that moves the log-odds furthest
    towards the decision boundary, until the label flips (at most `max_features` changes).
    Output: the ordered list of changed features and the counterfactual flow. Robustness is
    measured as agreement between the counterfactual of a flow and that of its perturbed
    version (feature-set Jaccard, same first feature) and as transfer validity: does the
    original counterfactual's edit still flip the perturbed flow?
    The counterfactual lives in the model's feature space; it is not dependency-checked.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


class LimeExplainer:
    def __init__(self, model_trainer, X_train: pd.DataFrame, num_samples: int = 1000,
                 background_size: int = 2000, seed: int = 0):
        from lime.lime_tabular import LimeTabularExplainer
        self.model = model_trainer
        self.names = list(model_trainer.feature_names_)
        bg = X_train[self.names]
        if len(bg) > background_size:
            bg = bg.sample(background_size, random_state=seed)
        self._bg = bg.to_numpy(dtype=float)
        self._cls = LimeTabularExplainer
        self.num_samples = num_samples

    def _predict(self, A: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(pd.DataFrame(A, columns=self.names)))

    def explain(self, x: pd.Series, seed: int) -> np.ndarray:
        """Weight vector (len = n features) for the attack class."""
        ex = self._cls(self._bg, feature_names=self.names, class_names=["benign", "attack"],
                       mode="classification", discretize_continuous=True, random_state=seed)
        e = ex.explain_instance(x[self.names].to_numpy(dtype=float), self._predict,
                                num_features=len(self.names), num_samples=self.num_samples, labels=(1,))
        w = np.zeros(len(self.names))
        for i, val in e.as_map()[1]:
            w[i] = val
        return w


class GreedyCounterfactual:
    def __init__(self, model_trainer, X_train: pd.DataFrame, scale: pd.Series,
                 max_features: int = 10, n_neighbours: int = 3):
        self.model = model_trainer
        self.names = list(model_trainer.feature_names_)
        self.X = X_train[self.names].to_numpy(dtype=float)
        self.pred = np.asarray(model_trainer.predict(X_train[self.names])).astype(int)
        self.scale = scale.reindex(self.names).fillna(1.0).to_numpy(dtype=float)
        self.max_features = max_features
        self.n_neighbours = n_neighbours

    def _margin(self, A: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_margin(pd.DataFrame(A, columns=self.names)), dtype=float)

    def explain(self, x: pd.Series) -> Dict:
        xv = x[self.names].to_numpy(dtype=float)
        y = int(self.model.predict(pd.DataFrame([xv], columns=self.names))[0])
        other = np.flatnonzero(self.pred != y)
        if not len(other):
            return {"found": False, "features": [], "point": None, "original_pred": y}
        d = (np.abs(self.X[other] - xv) / self.scale).sum(axis=1)
        sign = -1.0 if y == 1 else 1.0          # direction the margin must move to flip
        for nn in other[np.argsort(d, kind="stable")[: self.n_neighbours]]:
            target = self.X[nn]
            cur = xv.copy()
            changed: List[int] = []
            free = [i for i in range(len(xv)) if target[i] != cur[i]]
            for _ in range(min(self.max_features, len(free))):
                C = np.repeat(cur[None, :], len(free), axis=0)
                C[np.arange(len(free)), free] = target[free]
                m = self._margin(C)
                j = int(np.argmax(sign * m))
                cur = C[j]
                changed.append(free.pop(j))
                if (m[j] > 0) != (y == 1):
                    return {"found": True, "features": [self.names[i] for i in changed], "point": cur,
                            "original_pred": y}
        return {"found": False, "features": [], "point": None, "original_pred": y}

    def transfer_flips(self, cf: Dict, x_new: pd.Series) -> Optional[bool]:
        """Apply cf's edits (its changed features set to its values) to x_new: does the label flip?"""
        if not cf["found"]:
            return None
        xv = x_new[self.names].to_numpy(dtype=float).copy()
        idx = [self.names.index(f) for f in cf["features"]]
        y_new = int(self.model.predict(pd.DataFrame([xv], columns=self.names))[0])
        xv[idx] = cf["point"][idx]
        return int(self.model.predict(pd.DataFrame([xv], columns=self.names))[0]) != y_new


def counterfactual_agreement(a: Dict, b: Dict) -> Dict:
    if not (a["found"] and b["found"]):
        return {"cf_jaccard": None, "cf_same_first": None, "cf_size_diff": None}
    sa, sb = set(a["features"]), set(b["features"])
    return {"cf_jaccard": len(sa & sb) / len(sa | sb),
            "cf_same_first": a["features"][0] == b["features"][0],
            "cf_size_diff": len(b["features"]) - len(a["features"])}
