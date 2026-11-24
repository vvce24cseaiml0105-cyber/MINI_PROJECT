"""
Explanation Robustness Score (ERS) calculation module for XAI-IDS.
Implements the candidate normalized symmetric L1 explanation similarity metric.
"""

from typing import Dict, Any, Union, Optional
import numpy as np

from src.config import ERS_FORMULA_VERSION, ERS_DEFINITION_TITLE
from src.validation import validate_feature_vector, ERSError


def compute_ers(
    phi: np.ndarray,
    phi_prime: np.ndarray,
    formula_version: str = ERS_FORMULA_VERSION,
) -> Dict[str, Any]:
    """
    Computes the Explanation Robustness Score (ERS) between an original SHAP vector (phi)
    and a perturbed SHAP vector (phi_prime).

    Mathematical Definition:
        delta = sum(|phi_i - phi'_i|)   [L1 distance between explanation attributions]
        magnitude = (sum(|phi_i|) + sum(|phi'_i|)) / 2  [Mean L1 explanation mass]
        
        If magnitude > 0:
            ERS = 1 - delta / (2 * magnitude)
        If magnitude == 0:
            ERS = 1.0 (Identical zero-explanation edge case)

    Properties:
        - Bounded: ERS in [0.0, 1.0] (clamped for floating-point tolerance).
        - Symmetric: ERS(phi, phi') == ERS(phi', phi).
        - Identity: ERS(phi, phi) == 1.0 for any vector phi.
        - Orthogonal / opposite support: ERS drops to 0.0.

    Label:
        'Operational ERS Definition — Normalised SHAP Explanation Similarity'

    Limitations:
        - ERS measures explanation stability / similarity under perturbation;
          it does NOT measure ground-truth causal correctness or classification accuracy.
    """
    phi_arr = np.asarray(phi, dtype=float)
    phi_prime_arr = np.asarray(phi_prime, dtype=float)

    # 1. Validation of inputs
    if phi_arr.ndim != 1 or phi_prime_arr.ndim != 1:
        raise ERSError("Both phi and phi_prime must be 1-dimensional vectors.")
    if phi_arr.shape[0] != phi_prime_arr.shape[0]:
        raise ERSError(
            f"Vector dimension mismatch: phi has {phi_arr.shape[0]}, "
            f"phi_prime has {phi_prime_arr.shape[0]} features."
        )
    if np.any(np.isnan(phi_arr)) or np.any(np.isnan(phi_prime_arr)):
        raise ERSError("Explanation vectors must not contain NaN values.")
    if np.any(np.isinf(phi_arr)) or np.any(np.isinf(phi_prime_arr)):
        raise ERSError("Explanation vectors must not contain infinite values.")

    dim = phi_arr.shape[0]
    if dim == 0:
        raise ERSError("Cannot compute ERS for empty 0-dimensional vectors.")

    # 2. L1 Distance (delta)
    delta = float(np.sum(np.abs(phi_arr - phi_prime_arr)))

    # 3. Normalizing magnitude
    l1_phi = float(np.sum(np.abs(phi_arr)))
    l1_phi_prime = float(np.sum(np.abs(phi_prime_arr)))
    magnitude = (l1_phi + l1_phi_prime) / 2.0

    # 4. Score computation & edge cases
    is_zero_vector = False
    if magnitude == 0.0:
        # Both vectors are identically zero: explanations are identical
        raw_ers = 1.0
        is_zero_vector = True
    else:
        raw_ers = 1.0 - (delta / (2.0 * magnitude))

    # 5. Numerical clipping to strict [0.0, 1.0]
    clamped_ers = float(np.clip(raw_ers, 0.0, 1.0))

    return {
        "ers": clamped_ers,
        "raw_ers": float(raw_ers),
        "l1_distance": delta,
        "magnitude": magnitude,
        "l1_phi": l1_phi,
        "l1_phi_prime": l1_phi_prime,
        "dimension": dim,
        "is_zero_vector": is_zero_vector,
        "formula_version": formula_version,
        "metric_title": ERS_DEFINITION_TITLE,
    }


def explain_ers_score_meaning(score: float) -> str:
    """Translates a numerical ERS score into a descriptive qualitative interpretation."""
    if score >= 0.95:
        return "Extremely High Stability (explanation attribution virtually unchanged)"
    elif score >= 0.80:
        return "High Stability (minor feature attribution fluctuation, dominant features preserved)"
    elif score >= 0.60:
        return "Moderate Stability (noticeable shift in feature contributions)"
    elif score >= 0.40:
        return "Low Stability (substantial reallocation of explanation weight)"
    else:
        return "Severe Instability (features swapped roles or explanation flipped completely)"
