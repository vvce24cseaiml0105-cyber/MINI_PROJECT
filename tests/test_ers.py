"""
Unit tests for Explanation Robustness Score (ERS) calculation in XAI-IDS:
- Identical explanation vectors
- Different explanation vectors
- Zero vectors edge case
- Symmetry property
- Numerical bounds verification [0.0, 1.0]
- Input validation (NaNs, infs, dimension mismatch)
"""

import pytest
import numpy as np

from src.ers import compute_ers
from src.validation import ERSError


def test_ers_identical_vectors():
    phi = np.array([0.5, -0.3, 1.2, 0.0, -0.8])
    phi_prime = np.array([0.5, -0.3, 1.2, 0.0, -0.8])

    res = compute_ers(phi, phi_prime)
    assert res["ers"] == 1.0
    assert res["l1_distance"] == 0.0
    assert res["magnitude"] == pytest.approx(np.sum(np.abs(phi)))
    assert not res["is_zero_vector"]


def test_ers_different_vectors():
    phi = np.array([1.0, 2.0, 0.0])
    phi_prime = np.array([0.5, 1.0, 0.5])

    res = compute_ers(phi, phi_prime)
    assert 0.0 < res["ers"] < 1.0
    assert res["l1_distance"] == pytest.approx(0.5 + 1.0 + 0.5)  # 2.0
    assert res["magnitude"] == pytest.approx((3.0 + 2.0) / 2.0)  # 2.5
    # ERS = 1 - 2.0 / (2 * 2.5) = 1 - 0.4 = 0.6
    assert res["ers"] == pytest.approx(0.6)


def test_ers_zero_vectors():
    phi = np.zeros(5)
    phi_prime = np.zeros(5)

    res = compute_ers(phi, phi_prime)
    assert res["ers"] == 1.0
    assert res["is_zero_vector"] is True
    assert res["magnitude"] == 0.0
    assert res["l1_distance"] == 0.0


def test_ers_symmetry():
    phi = np.array([0.45, -1.2, 0.88, 3.4])
    phi_prime = np.array([0.12, -0.9, 1.15, 2.8])

    res_1 = compute_ers(phi, phi_prime)
    res_2 = compute_ers(phi_prime, phi)

    assert res_1["ers"] == pytest.approx(res_2["ers"])
    assert res_1["l1_distance"] == pytest.approx(res_2["l1_distance"])
    assert res_1["magnitude"] == pytest.approx(res_2["magnitude"])


def test_ers_numerical_bounds():
    # Extreme opposite vectors
    phi = np.array([10.0, -10.0])
    phi_prime = np.array([-10.0, 10.0])

    res = compute_ers(phi, phi_prime)
    assert 0.0 <= res["ers"] <= 1.0
    assert res["ers"] == 0.0

    # Random trials to check strictly inside [0, 1]
    np.random.seed(42)
    for _ in range(50):
        v1 = np.random.normal(0, 1, 10)
        v2 = np.random.normal(0, 1, 10)
        r = compute_ers(v1, v2)
        assert 0.0 <= r["ers"] <= 1.0


def test_ers_dimension_mismatch():
    phi = np.array([1.0, 2.0])
    phi_prime = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ERSError):
        compute_ers(phi, phi_prime)


def test_ers_nan_and_inf_handling():
    phi = np.array([1.0, np.nan])
    phi_prime = np.array([1.0, 2.0])

    with pytest.raises(ERSError):
        compute_ers(phi, phi_prime)

    phi_inf = np.array([1.0, np.inf])
    with pytest.raises(ERSError):
        compute_ers(phi_inf, phi_prime)
