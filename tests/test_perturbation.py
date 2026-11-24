"""
Unit tests for domain constraint validation and perturbation candidate generation in XAI-IDS:
- Domain constraint validation for ports, binary flags, and counts
- Invalid perturbation rejection
- Observed domain candidate generation
"""

import pytest
import numpy as np
import pandas as pd

from src.validation import validate_feature_value_constraint
from src.config import FEATURE_CONSTRAINTS


def test_destination_port_constraints():
    # Valid port
    valid, _ = validate_feature_value_constraint("Destination Port", 80, FEATURE_CONSTRAINTS)
    assert valid is True

    valid_edge, _ = validate_feature_value_constraint("Destination Port", 65535, FEATURE_CONSTRAINTS)
    assert valid_edge is True

    # Invalid port > 65535
    invalid_high, reason = validate_feature_value_constraint("Destination Port", 70000, FEATURE_CONSTRAINTS)
    assert invalid_high is False
    assert "above maximum" in reason

    # Invalid negative port
    invalid_neg, reason = validate_feature_value_constraint("Destination Port", -1, FEATURE_CONSTRAINTS)
    assert invalid_neg is False
    assert "below minimum" in reason

    # Invalid floating port
    invalid_float, reason = validate_feature_value_constraint("Destination Port", 80.5, FEATURE_CONSTRAINTS)
    assert invalid_float is False
    assert "non-integer" in reason


def test_tcp_binary_flag_constraints():
    # Valid binary flags
    v0, _ = validate_feature_value_constraint("Fwd PSH Flags", 0, FEATURE_CONSTRAINTS)
    v1, _ = validate_feature_value_constraint("Fwd PSH Flags", 1, FEATURE_CONSTRAINTS)
    assert v0 is True
    assert v1 is True

    # Invalid non-binary values
    inv_2, reason = validate_feature_value_constraint("Fwd PSH Flags", 2, FEATURE_CONSTRAINTS)
    assert inv_2 is False
    assert "exactly 0 or 1" in reason

    inv_neg, _ = validate_feature_value_constraint("SYN Flag Count", -1, FEATURE_CONSTRAINTS)
    assert inv_neg is False

    inv_frac, _ = validate_feature_value_constraint("ACK Flag Count", 0.5, FEATURE_CONSTRAINTS)
    assert inv_frac is False


def test_nan_and_inf_perturbation_rejection():
    inv_nan, _ = validate_feature_value_constraint("Destination Port", np.nan, FEATURE_CONSTRAINTS)
    assert inv_nan is False

    inv_inf, _ = validate_feature_value_constraint("Flow Duration", np.inf, FEATURE_CONSTRAINTS)
    assert inv_inf is False
