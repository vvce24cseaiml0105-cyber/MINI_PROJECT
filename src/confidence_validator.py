"""
Confidence preservation checks for XAI-IDS (research plan, Phase 2).

A perturbed candidate is *confidence-preserving at tolerance t* when
    1. its predicted label equals the original predicted label, and
    2. the change in model confidence is within t, on one of two scales:
         probability scale: |P'(attack) - P(attack)| <= t
         log-odds scale:    |margin' - margin|       <= t   (raw booster output)

The "probability" is the classifier's predict_proba output. Unless calibration has been
established it must be treated as a model score, not a calibrated probability.
The log-odds scale is the scale TreeExplainer SHAP values sum to, and it does not saturate
when the model is near-certain, which is the usual case for this IDS.

Every tolerance is evaluated on the SAME pool of domain-valid candidates, so differences
between tolerances reflect the filter alone (matched comparison), and eligibility
coverage is reported next to robustness so the two are never confused.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.config import CONFIDENCE_TOLERANCES, MARGIN_TOLERANCES
from src.validation import PerturbationError, safe_rate

# Absorbs floating-point error so that a change of exactly t passes tolerance t.
TOLERANCE_EPS = 1e-12

SCALE_PROBABILITY = "probability"
SCALE_MARGIN = "log-odds"


def tolerance_key(tolerance: float) -> str:
    """Column name for a probability-scale tolerance, e.g. 0.01 -> 'conf_ok_t0.01'."""
    return f"conf_ok_t{tolerance:g}"


def margin_tolerance_key(tolerance: float) -> str:
    """Column name for a log-odds-scale tolerance, e.g. 0.25 -> 'margin_ok_t0.25'."""
    return f"margin_ok_t{tolerance:g}"


def validate_tolerances(tolerances: Iterable[float], upper: float = 1.0,
                        allow_empty: bool = False) -> List[float]:
    """Checks tolerances are finite and in (0, upper]; returns them sorted and de-duplicated."""
    tols = sorted({float(t) for t in tolerances})
    if not tols and not allow_empty:
        raise PerturbationError("At least one confidence tolerance is required.")
    for t in tols:
        if not np.isfinite(t) or t <= 0.0 or t > upper:
            raise PerturbationError(f"Confidence tolerance must be in (0, {upper:g}], got {t}.")
    return tols


def validate_margin_tolerances(tolerances: Iterable[float]) -> List[float]:
    """Log-odds tolerances: finite and positive. An empty list disables the margin scale."""
    return validate_tolerances(tolerances, upper=np.inf, allow_empty=True)


def _check_probability(p: float, name: str) -> float:
    p = float(p)
    if not np.isfinite(p) or p < 0.0 or p > 1.0:
        raise PerturbationError(f"{name} must be a finite score in [0, 1], got {p}.")
    return p


def evaluate_confidence(
    original_pred: int,
    perturbed_pred: int,
    original_proba_attack: float,
    perturbed_proba_attack: float,
    tolerances: Sequence[float] = CONFIDENCE_TOLERANCES,
    original_margin: Optional[float] = None,
    perturbed_margin: Optional[float] = None,
    margin_tolerances: Sequence[float] = MARGIN_TOLERANCES,
) -> Dict[str, Any]:
    """
    Evaluates label and confidence preservation for one candidate.

    Returns:
        label_preserved     - predicted label unchanged
        prob_change         - signed change P'(attack) - P(attack)
        abs_prob_change     - |prob_change|
        conf_ok_t<tol>      - label_preserved AND abs_prob_change <= tol
        margin_change, abs_margin_change, margin_ok_t<tol>
                            - the same on the log-odds scale; None when margins are not given
    """
    p0 = _check_probability(original_proba_attack, "original_proba_attack")
    p1 = _check_probability(perturbed_proba_attack, "perturbed_proba_attack")
    tols = validate_tolerances(tolerances)
    m_tols = validate_margin_tolerances(margin_tolerances)

    label_preserved = int(original_pred) == int(perturbed_pred)
    change = p1 - p0

    out: Dict[str, Any] = {
        "label_preserved": label_preserved,
        "prob_change": change,
        "abs_prob_change": abs(change),
    }
    for t in tols:
        out[tolerance_key(t)] = bool(label_preserved and abs(change) <= t + TOLERANCE_EPS)

    if original_margin is not None and perturbed_margin is not None:
        m0, m1 = float(original_margin), float(perturbed_margin)
        if not (np.isfinite(m0) and np.isfinite(m1)):
            raise PerturbationError("Model margins must be finite.")
        m_change = m1 - m0
        out["margin_change"] = m_change
        out["abs_margin_change"] = abs(m_change)
        for t in m_tols:
            out[margin_tolerance_key(t)] = bool(label_preserved and abs(m_change) <= t + TOLERANCE_EPS)
    else:
        out["margin_change"] = None
        out["abs_margin_change"] = None
        for t in m_tols:
            out[margin_tolerance_key(t)] = None
    return out


def empty_confidence_fields(
    tolerances: Sequence[float] = CONFIDENCE_TOLERANCES,
    margin_tolerances: Sequence[float] = MARGIN_TOLERANCES,
) -> Dict[str, Any]:
    """Fields for candidates that never reached the model (domain-invalid): all None, not False."""
    out: Dict[str, Any] = {"label_preserved": None, "prob_change": None, "abs_prob_change": None,
                           "margin_change": None, "abs_margin_change": None}
    for t in validate_tolerances(tolerances):
        out[tolerance_key(t)] = None
    for t in validate_margin_tolerances(margin_tolerances):
        out[margin_tolerance_key(t)] = None
    return out


def _ers_stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean_ers": None, "median_ers": None, "std_ers": None}
    arr = np.asarray(values, dtype=float)
    return {
        "mean_ers": float(np.mean(arr)),
        "median_ers": float(np.median(arr)),
        "std_ers": float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
    }


def build_confidence_profile(
    records: List[Dict[str, Any]],
    tolerances: Sequence[float] = CONFIDENCE_TOLERANCES,
    margin_tolerances: Sequence[float] = (),
) -> List[Dict[str, Any]]:
    """
    Summarises one candidate pool at every tolerance on each scale, plus a label-only row
    (scale None, tolerance None).

    Denominators are explicit:
        n_valid          - domain-valid candidates (the shared pool)
        n_label_kept     - of those, predicted label unchanged
        n_eligible       - of those, also within the confidence tolerance
        eligibility_rate - n_eligible / n_valid          (None when n_valid == 0)
        retention_given_label - n_eligible / n_label_kept (None when n_label_kept == 0)
    ERS statistics are computed on eligible candidates only; None when there are none.
    """
    tols = validate_tolerances(tolerances)
    m_tols = validate_margin_tolerances(margin_tolerances)
    valid = [r for r in records if r.get("is_valid")]
    label_kept = [r for r in valid if r.get("label_preserved")]

    rows: List[Dict[str, Any]] = []
    label_ers = [r["ers"] for r in label_kept if r.get("ers") is not None]
    rows.append({
        "scale": None,
        "tolerance": None,
        "filter": "label only",
        "n_valid": len(valid),
        "n_label_kept": len(label_kept),
        "n_eligible": len(label_kept),
        "eligibility_rate": safe_rate(len(label_kept), len(valid)),
        "retention_given_label": safe_rate(len(label_kept), len(label_kept)),
        **_ers_stats(label_ers),
    })

    filters = [(SCALE_PROBABILITY, t, tolerance_key(t), f"label + |dP| <= {t:g}") for t in tols]
    filters += [(SCALE_MARGIN, t, margin_tolerance_key(t), f"label + |dLogOdds| <= {t:g}")
                for t in m_tols]
    for scale, t, key, label in filters:
        eligible = [r for r in label_kept if r.get(key)]
        ers = [r["ers"] for r in eligible if r.get("ers") is not None]
        rows.append({
            "scale": scale,
            "tolerance": t,
            "filter": label,
            "n_valid": len(valid),
            "n_label_kept": len(label_kept),
            "n_eligible": len(eligible),
            "eligibility_rate": safe_rate(len(eligible), len(valid)),
            "retention_given_label": safe_rate(len(eligible), len(label_kept)),
            **_ers_stats(ers),
        })
    return rows
