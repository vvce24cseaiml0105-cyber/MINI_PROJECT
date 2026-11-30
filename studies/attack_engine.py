"""
Constrained explanation attacks at equal query budgets (proposal P4; also used by P3).

Model interface (src/model_instability.TreeFamily): score(X) (log-odds for XGBoost families),
predict(X), shap(X). A proposal is feasible when
    - the edited value passes the per-feature domain check,
    - mode "coupled": the coupled edit is feasible and the flow introduces no new failure of the
      31 CICFlowMeter rules (differential check); mode "single": one feature changes, unchecked,
    - the predicted label equals that of x0,
    - |score(x) - score(x0)| <= margin_tolerance (when set),
    - monitor(x, phi) <= monitor_threshold (when set: an adaptive attacker who knows the monitor).
Every evaluated proposal counts as one query.

Policies (budget B):
    random       random walk: B/16 steps of 16 proposals, move to a random feasible one
    greedy       same steps, move to the feasible proposal least similar to the original explanation
    evolutionary population 16; each generation mutates the 8 best feasible flows (one edit each)
    multi_edit   B independent draws, each 1-4 random edits applied to x0 at once; keep the best
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.coupled_perturbation import coupled_perturb
from src.explanation_attack import CONTROLLABLE_FEATURES
from src.network_constraints import STATUS_FAIL, evaluate_rules
from src.robustness_metrics import compare_explanations
from src.validation import validate_feature_value_constraint

POLICIES = ("random", "greedy", "evolutionary", "multi_edit")
BATCH = 16


@dataclass
class AttackSpec:
    policy: str = "greedy"
    budget: int = 192
    mode: str = "coupled"
    margin_tolerance: Optional[float] = None
    objective: str = "ers"            # "ers" (feature level) or "ers_group" (group level, needs group matrix)
    seed: int = 0


class AttackEngine:
    def __init__(self, model, training_df: pd.DataFrame, constraints: Dict, feature_names: Sequence[str],
                 features: Sequence[str] = CONTROLLABLE_FEATURES, group_matrix: Optional[np.ndarray] = None,
                 monitor: Optional[Callable[[pd.DataFrame, np.ndarray], np.ndarray]] = None,
                 monitor_threshold: Optional[float] = None):
        self.model = model
        self.names = list(feature_names)
        self.features = [f for f in features if f in self.names]
        self.constraints = constraints
        self.G = group_matrix
        self.monitor, self.monitor_threshold = monitor, monitor_threshold
        self._pool = {f: np.unique(training_df[f].dropna().to_numpy(dtype=float)) for f in self.features}

    # ------------------------------------------------------------------ proposals
    def _edit(self, x: pd.Series, mode: str, rng: np.random.RandomState) -> Optional[pd.Series]:
        f = self.features[rng.randint(len(self.features))]
        pool = self._pool[f]
        v = float(pool[rng.randint(len(pool))])
        if v == float(x[f]) and len(pool) > 1:
            v = float(pool[(np.searchsorted(pool, v) + 1) % len(pool)])
        ok, _ = validate_feature_value_constraint(f, v, self.constraints)
        if not ok:
            return None
        if mode == "coupled":
            cp = coupled_perturb(x, f, v)
            return cp.record[self.names].astype(float) if cp.feasible else None
        y = x.copy()
        y[f] = v
        return y

    # ------------------------------------------------------------------ evaluation
    def context(self, x0: pd.Series) -> Dict:
        x0 = x0[self.names].astype(float)
        X = pd.DataFrame([x0])
        return {"x0": x0, "y0": int(self.model.predict(X)[0]), "m0": float(self.model.score(X)[0]),
                "phi0": self.model.shap(X)[0], "failed0": (evaluate_rules(X).iloc[0] == STATUS_FAIL)}

    def similarity(self, phi0: np.ndarray, phi: np.ndarray, objective: str) -> float:
        if objective == "ers_group":
            return float(compare_explanations(phi0 @ self.G, phi @ self.G)["ers"])
        v = compare_explanations(phi0, phi)[objective]
        return 1.0 if v is None else float(v)

    def evaluate(self, ctx: Dict, rows: List[pd.Series], spec: AttackSpec):
        """Returns (feasible mask, similarity array (nan where infeasible), SHAP matrix) for rows."""
        n = len(rows)
        sims = np.full(n, np.nan)
        if not n:
            return np.zeros(0, bool), sims, np.zeros((0, len(self.names)))
        P = pd.DataFrame(rows).reset_index(drop=True)[self.names].astype(float)
        ok = np.asarray(self.model.predict(P)).astype(int) == ctx["y0"]
        if spec.mode == "coupled":
            st = evaluate_rules(P)
            pre = ctx["failed0"].reindex(st.columns).fillna(False).to_numpy(dtype=bool)
            ok &= ~((st == STATUS_FAIL).to_numpy() & ~pre).any(axis=1)
        if spec.margin_tolerance is not None:
            ok &= np.abs(np.asarray(self.model.score(P)) - ctx["m0"]) <= spec.margin_tolerance + 1e-12
        phis = np.zeros((n, len(self.names)))
        idx = np.flatnonzero(ok)
        if len(idx):
            phis[idx] = self.model.shap(P.iloc[idx])
            if self.monitor is not None and self.monitor_threshold is not None:
                ms = np.asarray(self.monitor(P.iloc[idx], phis[idx]))
                keep = ms <= self.monitor_threshold
                ok[idx[~keep]] = False
                idx = idx[keep]
            for i in idx:
                sims[i] = self.similarity(ctx["phi0"], phis[i], spec.objective)
        return ok, sims, phis

    # ------------------------------------------------------------------ search
    def run(self, x0: pd.Series, spec: AttackSpec) -> Dict:
        if spec.policy not in POLICIES:
            raise ValueError(spec.policy)
        rng = np.random.RandomState(spec.seed)
        ctx = self.context(x0)
        best_x, best_phi, best_s = ctx["x0"], ctx["phi0"], 1.0
        queries = feasible = 0

        def batch(parents: List[pd.Series], k: int):
            nonlocal queries, feasible
            rows, live = [], []
            for _ in range(k):
                base = parents[rng.randint(len(parents))]
                y = self._edit(base, spec.mode, rng)
                queries += 1
                if y is not None:
                    rows.append(y)
            ok, s, ph = self.evaluate(ctx, rows, spec)
            feasible += int(ok.sum())
            return rows, ok, s, ph

        if spec.policy in ("random", "greedy"):
            cur_x, cur_phi, cur_s = ctx["x0"], ctx["phi0"], 1.0
            for _ in range(spec.budget // BATCH):
                rows, ok, s, ph = batch([cur_x], BATCH)
                idx = np.flatnonzero(ok)
                if not len(idx):
                    continue
                if spec.policy == "greedy":
                    j = idx[np.nanargmin(s[idx])]
                    if s[j] >= cur_s:
                        continue
                else:
                    j = idx[rng.randint(len(idx))]
                cur_x, cur_phi, cur_s = rows[j], ph[j], float(s[j])
            best_x, best_phi, best_s = cur_x, cur_phi, cur_s
        elif spec.policy == "evolutionary":
            pop = [(1.0, ctx["x0"], ctx["phi0"])]
            for _ in range(spec.budget // BATCH):
                parents = [p[1] for p in sorted(pop, key=lambda t: t[0])[:BATCH // 2]]
                rows, ok, s, ph = batch(parents, BATCH)
                pop += [(float(s[i]), rows[i], ph[i]) for i in np.flatnonzero(ok)]
                pop = sorted(pop, key=lambda t: t[0])[:BATCH]
            best_s, best_x, best_phi = sorted(pop, key=lambda t: t[0])[0]
        else:  # multi_edit
            for _ in range(spec.budget // BATCH):
                rows = []
                for _ in range(BATCH):
                    y = ctx["x0"]
                    for _ in range(rng.randint(1, 5)):
                        y = self._edit(y, spec.mode, rng)
                        if y is None:
                            break
                    queries += 1
                    if y is not None:
                        rows.append(y)
                ok, s, ph = self.evaluate(ctx, rows, spec)
                feasible += int(ok.sum())
                idx = np.flatnonzero(ok)
                if len(idx):
                    j = idx[np.nanargmin(s[idx])]
                    if s[j] < best_s:
                        best_x, best_phi, best_s = rows[j], ph[j], float(s[j])

        cmp = compare_explanations(ctx["phi0"], best_phi)
        out = {"policy": spec.policy, "budget": spec.budget, "mode": spec.mode,
               "margin_tolerance": spec.margin_tolerance, "objective": spec.objective,
               "queries": queries, "feasible_proposals": feasible,
               "ers": cmp["ers"], "cosine": cmp["cosine"], "top5_overlap": cmp["top5_overlap"],
               "top1_changed": int(np.argmax(np.abs(ctx["phi0"]))) != int(np.argmax(np.abs(best_phi))),
               "final_margin_change": float(self.model.score(pd.DataFrame([best_x]))[0] - ctx["m0"])}
        if self.G is not None:
            out["ers_group"] = float(compare_explanations(ctx["phi0"] @ self.G, best_phi @ self.G)["ers"])
        out["_final_x"] = best_x
        out["_phi0"], out["_phi"] = ctx["phi0"], best_phi
        return out
