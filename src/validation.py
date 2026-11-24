"""
Validation utilities and domain check routines for XAI-IDS.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd


class XAIIDSError(Exception):
    """Base exception for XAI-IDS framework."""
    pass


class DatasetValidationError(XAIIDSError):
    """Raised when an uploaded dataset fails structural or schema validation."""
    pass


class ModelNotTrainedError(XAIIDSError):
    """Raised when an operation requires a trained model that has not yet been fitted."""
    pass


class PerturbationError(XAIIDSError):
    """Raised when perturbation constraints or domain checks fail."""
    pass


class ERSError(XAIIDSError):
    """Raised when Explanation Robustness Score computation encounters invalid arguments."""
    pass


def normalize_column_name(col_name: str) -> str:
    """
    Strips leading/trailing whitespace, converts multiple spaces to single space,
    and strips non-printable characters.
    """
    clean = str(col_name).strip()
    clean = " ".join(clean.split())
    return clean


def find_matching_feature(target_feature_name: str, available_columns: List[str]) -> Optional[str]:
    """
    Performs deterministic, case-insensitive, space-flexible matching
    to find a synopsis feature name in the dataset columns.
    Does NOT guess or match unrelated columns.
    """
    target_clean = normalize_column_name(target_feature_name).lower()
    
    # 1. Exact clean match
    for col in available_columns:
        if normalize_column_name(col).lower() == target_clean:
            return col
            
    # 2. Match with underscores vs spaces (e.g., 'Destination_Port' vs 'Destination Port')
    target_normalized = target_clean.replace(" ", "_").replace("-", "_")
    for col in available_columns:
        col_normalized = normalize_column_name(col).lower().replace(" ", "_").replace("-", "_")
        if col_normalized == target_normalized:
            return col
            
    return None


def validate_feature_vector(vec: np.ndarray, expected_dim: int, name: str = "feature_vector") -> None:
    """Validates that a feature or explanation vector is valid 1D and has expected dimension."""
    if not isinstance(vec, np.ndarray):
        raise ERSError(f"{name} must be a numpy ndarray, got {type(vec)}")
    if vec.ndim != 1:
        raise ERSError(f"{name} must be a 1D array, got shape {vec.shape}")
    if vec.shape[0] != expected_dim:
        raise ERSError(f"{name} dimension mismatch: expected {expected_dim}, got {vec.shape[0]}")
    if np.any(np.isnan(vec)):
        raise ERSError(f"{name} contains NaN values")
    if np.any(np.isinf(vec)):
        raise ERSError(f"{name} contains infinite values")


def validate_feature_value_constraint(
    feature_name: str, 
    value: Any, 
    constraints_dict: Dict[str, Dict[str, Any]]
) -> Tuple[bool, str]:
    """
    Checks if a perturbed feature value respects known domain constraints
    (e.g., non-negative counts, ports in 0-65535, flags in {0, 1}).
    Returns (is_valid, reason).
    """
    # Find matching constraint key
    key = normalize_column_name(feature_name).lower().replace(" ", "_")
    matched_rule = None
    for rule_key, rule in constraints_dict.items():
        if rule_key == key or rule_key in key or key in rule_key:
            matched_rule = rule
            break

    # If no specific rule registered, apply general sanity checks
    if matched_rule is None:
        if isinstance(value, (int, float, np.integer, np.floating)):
            if np.isnan(value) or np.isinf(value):
                return False, "Value cannot be NaN or infinite"
        return True, "Passed general sanity check"

    rule_type = matched_rule.get("type")
    min_val = matched_rule.get("min")
    max_val = matched_rule.get("max")

    try:
        val_float = float(value)
    except (ValueError, TypeError):
        return False, f"Value '{value}' cannot be converted to numeric"

    if np.isnan(val_float) or np.isinf(val_float):
        return False, "Value cannot be NaN or infinite"

    if rule_type == "binary":
        if val_float not in (0.0, 1.0):
            return False, f"Binary flag must be exactly 0 or 1, got {value}"
    elif rule_type == "integer":
        if not float(val_float).is_integer():
            return False, f"Expected integer value, got non-integer {value}"
        int_val = int(val_float)
        if min_val is not None and int_val < min_val:
            return False, f"Value {int_val} below minimum constraint {min_val}"
        if max_val is not None and int_val > max_val:
            return False, f"Value {int_val} above maximum constraint {max_val}"
    else:
        if min_val is not None and val_float < min_val:
            return False, f"Value {val_float} below minimum constraint {min_val}"
        if max_val is not None and val_float > max_val:
            return False, f"Value {val_float} above maximum constraint {max_val}"

    return True, "Valid"


def safe_rate(numerator: float, denominator: float) -> Optional[float]:
    """
    Returns numerator / denominator, or None when the denominator is zero.
    A rate with no eligible denominator is undefined (reported as N/A), not 0.
    """
    if denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)


def format_rate(rate: Optional[float], decimals: int = 1) -> str:
    """Formats a rate as a percentage, or 'N/A' when the rate is undefined."""
    if rate is None or (isinstance(rate, float) and np.isnan(rate)):
        return "N/A"
    return f"{rate:.{decimals}%}"


def rate_to_percent(rate: Optional[float]) -> float:
    """Converts a rate to a percentage for plotting; undefined rates become NaN (a gap, not 0)."""
    return float("nan") if rate is None else rate * 100.0
