"""
Explanation-directed search under prediction and confidence preservation (gap 1 of
AL-Essa et al., 2026: "an adversary could instead optimize an objective defined on the
explanation, maximizing attribution divergence subject to the constraint that the predicted
label and its confidence are preserved").

Black-box greedy random search, because the detector is a tree ensemble with no useful
gradient. Starting from a correctly classified record x0, each step proposes `n_proposals`
one-feature edits of the current flow (feature drawn from the attack feature set, value drawn
from that feature's observed training values) and evaluates them in one batch.

A proposal is feasible when
    - the per-feature domain check passes (src/validation.py),
    - mode "coupled": the coupled edit is feasible and the whole flow introduces no new
      dependency-rule failure relative to x0 (differential check, src/network_constraints.py),
    - the predicted label equals the label of x0,
    - |margin(x) - margin(x0)| <= margin_tolerance (log-odds), when a tolerance is set.

Search policies, run with the same query budget (n_steps x n_proposals):
    guided  - move to the feasible proposal with the lowest similarity to the ORIGINAL
              explanation, if it is lower than the current one (attack)
    random  - move to a uniformly drawn feasible proposal (random walk: drift that comes from
              moving the input, without optimising against the explanation)

Modes:
    single  - one feature changes per step and nothing else is adjusted (unconstrained:
              dependency rules are not enforced, but their status is logged)
    coupled - each step is a dependency-consistent coupled edit (src/coupled_perturbation.py)
"""

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.coupled_perturbation import coupled_perturb
from src.network_constraints import evaluate_rules, STATUS_FAIL
from src.robustness_metrics import compare_explanations
from src.validation import validate_feature_value_constraint, PerturbationError

MODE_SINGLE = "single"
MODE_COUPLED = "coupled"
POLICY_GUIDED = "guided"
POLICY_RANDOM = "random"
OBJECTIVES = ("ers", "cosine", "top5_overlap")

# Features a client-side attacker can plausibly set: forward-direction volume and packet sizes,
# timing (by delaying or pacing packets), and the client's initial TCP window. Rates are reached
# by changing duration. Destination port (fixed by the target service), backward counts
# (server behaviour) and Packet Length Mean (depends on backward traffic) are excluded.
CONTROLLABLE_FEATURES = (
    "Flow Duration", "Flow IAT Mean", "Fwd IAT Total",
    "Total Length of Fwd Packets", "Fwd Packet Length Max", "Total Fwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "Init_Win_bytes_forward",
)


@dataclass
class AttackConfig:
    features: Sequence[str] = CONTROLLABLE_FEATURES
    n_steps: int = 6
    n_proposals: int = 16
    objective: str = "ers"
    margin_tolerance: Optional[float] = None     # None: label preservation only
    seed: int = 0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["features"] = list(d["features"])
        return d


def top1_index(v: np.ndarray) -> int:
    return int(np.argmax(np.abs(np.asarray(v, dtype=float))))


class ExplanationAttack:
    """Runs guided or random search for one record. `experiment` is a PerturbationExperiment
    (it supplies the model, the SHAP manager, training values, constraints and feature scale)."""

    def __init__(self, experiment):
        self.exp = experiment
        self.names = list(experiment.feature_names)
        self._values: Dict[str, np.ndarray] = {}

    def _pool(self, feature: str) -> np.ndarray:
        if feature not in self._values:
            if feature not in self.exp.training_df.columns:
                raise PerturbationError(f"Feature '{feature}' not in training data")
            self._values[feature] = np.unique(self.exp.training_df[feature].dropna().to_numpy(dtype=float))
        return self._values[feature]

    def _propose(self, x: pd.Series, mode: str, rng: np.random.RandomState, features: Sequence[str]):
        f = features[rng.randint(len(features))]
        pool = self._pool(f)
        v = float(pool[rng.randint(len(pool))])
        if v == float(x[f]) and len(pool) > 1:
            v = float(pool[(np.searchsorted(pool, v) + 1) % len(pool)])
        ok, _ = validate_feature_value_constraint(f, v, self.exp.constraints)
        if not ok:
            return f, v, None
        if mode == MODE_COUPLED:
            cp = coupled_perturb(x, f, v)
            return f, v, (cp.record if cp.feasible else None)
        y = x.copy()
        y[f] = v
        return f, v, y

    def run(self, x0: pd.Series, mode: str, policy: str, config: AttackConfig) -> Dict:
        if mode not in (MODE_SINGLE, MODE_COUPLED):
            raise PerturbationError(f"Unknown mode '{mode}'")
        if policy not in (POLICY_GUIDED, POLICY_RANDOM):
            raise PerturbationError(f"Unknown policy '{policy}'")
        if config.objective not in OBJECTIVES:
            raise PerturbationError(f"Unknown objective '{config.objective}'")
        model, shap_mgr = self.exp.model_trainer, self.exp.shap_manager
        rng = np.random.RandomState(config.seed)
        x0 = x0[self.names].astype(float)
        base = pd.DataFrame([x0])
        y0 = int(model.predict(base)[0])
        m0 = float(model.predict_margin(base)[0])
        phi0 = shap_mgr.extract_shap_matrix(base)[0]
        rules0 = evaluate_rules(base).iloc[0]
        failed0 = (rules0 == STATUS_FAIL)

        x, phi, score = x0.copy(), phi0, 1.0
        queries = feasible_total = accepted = 0
        path: List[str] = []
        for _ in range(config.n_steps):
            props = [self._propose(x, mode, rng, config.features) for _ in range(config.n_proposals)]
            queries += len(props)
            live = [(f, v, r) for f, v, r in props if r is not None]
            if not live:
                continue
            P = pd.DataFrame([r for _, _, r in live]).reset_index(drop=True)[self.names].astype(float)
            status = evaluate_rules(P)
            introduced = ((status == STATUS_FAIL) & ~failed0.reindex(status.columns).to_numpy()).any(axis=1).to_numpy()
            labels = np.asarray(model.predict(P)).astype(int)
            margins = np.asarray(model.predict_margin(P), dtype=float)
            ok = labels == y0
            if mode == MODE_COUPLED:
                ok &= ~introduced
            if config.margin_tolerance is not None:
                ok &= np.abs(margins - m0) <= config.margin_tolerance + 1e-12
            idx = np.flatnonzero(ok)
            feasible_total += len(idx)
            if not len(idx):
                continue
            S = shap_mgr.extract_shap_matrix(P.iloc[idx])
            vals = [compare_explanations(phi0, s)[config.objective] for s in S]
            sims = np.array([1.0 if v is None else float(v) for v in vals])
            if policy == POLICY_GUIDED:
                j = int(np.argmin(sims))
                if sims[j] >= score:
                    continue
            else:
                j = int(rng.randint(len(idx)))
            k = idx[j]
            x, phi, score = P.iloc[k].copy(), S[j], float(sims[j])
            accepted += 1
            path.append(live[k][0])

        final = pd.DataFrame([x])
        cmp = compare_explanations(phi0, phi)
        status = evaluate_rules(final).iloc[0]
        new_fail = [rid for rid, s in status.items() if s == STATUS_FAIL and not failed0.get(rid, False)]
        delta = (x - x0).abs()
        return {
            "mode": mode, "policy": policy, "objective": config.objective,
            "margin_tolerance": config.margin_tolerance,
            "original_pred": y0, "original_margin": m0,
            "final_margin": float(model.predict_margin(final)[0]),
            "ers": cmp["ers"], "cosine": cmp["cosine"], "top5_overlap": cmp["top5_overlap"],
            "top1_changed": top1_index(phi0) != top1_index(phi) if accepted else False,
            "original_top1": self.names[top1_index(phi0)], "final_top1": self.names[top1_index(phi)],
            "steps_accepted": accepted, "queries": queries, "feasible_proposals": feasible_total,
            "edited_features": ",".join(dict.fromkeys(path)),
            "n_features_changed": int((delta > 0).sum()),
            "input_change_norm": float((delta / self.exp.feature_scale_.reindex(self.names)).sum()),
            "final_dependency_valid": not new_fail,
            "final_rules_introduced": ",".join(new_fail),
        }
