"""
Unit tests for dependency-preserving (coupled) perturbation.
"""

import numpy as np
import pandas as pd
import pytest

from src.coupled_perturbation import coupled_perturb
from src.network_constraints import validate_perturbation, evaluate_rules, STATUS_FAIL
from tests.test_network_constraints import consistent_flow


def _check(feature, value, flow=None):
    orig = consistent_flow() if flow is None else flow
    cp = coupled_perturb(orig, feature, value)
    chk = validate_perturbation(orig, cp.record)
    return orig, cp, chk


# Features that single-feature perturbation can almost never change consistently
@pytest.mark.parametrize("feature, value", [
    ("Flow Duration", 2_500_000),
    ("Flow Bytes/s", 4000.0),
    ("Flow Packets/s", 3.0),
    ("Fwd Packets/s", 10.0),
    ("Bwd Packets/s", 1.0),
    ("Total Fwd Packets", 9),
    ("Total Fwd Packets", 1),
    ("Total Backward Packets", 5),
    ("Total Backward Packets", 1),
    ("Total Backward Packets", 0),
    ("Down/Up Ratio", 2),
    ("Total Length of Fwd Packets", 520),
    ("Total Length of Fwd Packets", 2000),     # mean above current max -> max widened
    ("Total Length of Bwd Packets", 300),      # mean below current min -> min widened
    ("Fwd Packet Length Mean", 110.0),
    ("Bwd Packet Length Mean", 250.0),
    ("Fwd Packet Length Max", 140),
    ("Bwd Packet Length Min", 150),
    ("Max Packet Length", 450),
    ("Min Packet Length", 50),
    ("Packet Length Mean", 200.0),
    ("Average Packet Size", 220.0),
    ("Packet Length Std", 80.0),
    ("Packet Length Variance", 900.0),
    ("Flow IAT Mean", 600_000),                # above current max -> max raised
    ("Fwd IAT Min", 350_000),                  # above current mean -> mean/max raised
    ("Fwd IAT Total", 300_000),                # below current max -> max/mean/min lowered
    ("Idle Mean", 10.0),
    ("act_data_pkt_fwd", 3),
    ("Destination Port", 443),
])
def test_coupled_candidates_pass_dependency_rules(feature, value):
    orig, cp, chk = _check(feature, value)
    assert cp.feasible, cp.note
    assert chk.valid, (feature, chk.introduced, cp.changed_features)
    assert not (evaluate_rules(cp.record) == STATUS_FAIL).any(axis=None)


def test_root_targets_take_requested_value_exactly():
    for feature, value in [("Flow Duration", 2_500_000), ("Total Fwd Packets", 9), ("Destination Port", 443)]:
        _, cp, _ = _check(feature, value)
        assert cp.realized_value == value


def test_solved_targets_realize_close_to_request():
    _, cp, _ = _check("Flow Bytes/s", 4000.0)
    assert cp.realized_value == pytest.approx(4000.0, rel=1e-5)
    assert cp.changed_features == sorted(["Flow Duration", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"])
    _, cp, _ = _check("Fwd Packet Length Mean", 110.0)
    assert cp.realized_value == pytest.approx(110.0)
    assert cp.record["Total Length of Fwd Packets"] == 440


def test_duration_change_rescales_all_rates_only():
    orig, cp, _ = _check("Flow Duration", 2_000_000)
    assert set(cp.changed_features) == {"Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"}
    assert cp.record["Flow Packets/s"] == pytest.approx(orig["Flow Packets/s"] / 2)


def test_fwd_count_keeps_mean_size_and_updates_dependents():
    orig, cp, _ = _check("Total Fwd Packets", 8)
    r = cp.record
    assert r["Fwd Packet Length Mean"] == pytest.approx(orig["Fwd Packet Length Mean"])
    assert r["Total Length of Fwd Packets"] == 800
    assert r["Down/Up Ratio"] == np.floor(2 / 8)
    assert r["Flow Packets/s"] == pytest.approx(10.0)
    # Packet Length Mean keeps the double-counted 60-byte first fwd packet
    assert r["Packet Length Mean"] == pytest.approx((800 + 600 + 60) / 11)


def test_single_packet_direction_is_degenerate():
    _, cp, _ = _check("Total Backward Packets", 1)
    r = cp.record
    assert r["Bwd Packet Length Min"] == r["Bwd Packet Length Max"] == r["Total Length of Bwd Packets"] == 300
    assert r["Bwd Packet Length Std"] == 0
    assert r["Bwd IAT Total"] == r["Bwd IAT Max"] == 0


def test_removing_bwd_traffic_zeros_bwd_stats():
    _, cp, _ = _check("Total Backward Packets", 0)
    r = cp.record
    for c in ["Total Length of Bwd Packets", "Bwd Packet Length Max", "Bwd Packet Length Mean", "Bwd Packets/s"]:
        assert r[c] == 0
    assert r["Min Packet Length"] == r["Fwd Packet Length Min"]


def test_infeasible_target_is_flagged_and_rejected():
    # Fwd max below the fwd mean (100) is impossible without changing bytes
    orig, cp, chk = _check("Fwd Packet Length Max", 80)
    assert not cp.feasible and "mean" in cp.note
    assert cp.realized_value == 80
    assert not chk.valid


def test_infeasible_rate_still_differs_from_original():
    flow = consistent_flow()
    for c in ["Total Backward Packets", "Total Length of Bwd Packets", "Bwd Packet Length Max",
              "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Bwd Packets/s"]:
        flow[c] = 0
    flow["Min Packet Length"] = flow["Fwd Packet Length Min"]
    flow["Down/Up Ratio"] = 0
    # bwd rate > 0 with no bwd packets cannot be reached by changing duration
    _, cp, chk = _check("Bwd Packets/s", 5.0, flow=flow)
    assert not cp.feasible
    assert cp.realized_value == 5.0
    assert not chk.valid


def test_output_has_same_index_and_original_untouched():
    orig = consistent_flow()
    before = orig.copy()
    cp = coupled_perturb(orig, "Total Fwd Packets", 7)
    assert list(cp.record.index) == list(orig.index)
    pd.testing.assert_series_equal(orig, before)


def test_float32_inputs_still_consistent():
    orig = consistent_flow().astype(np.float32).astype(float)
    for feature, value in [("Total Fwd Packets", 6), ("Flow Bytes/s", 3000.0), ("Packet Length Mean", 180.0)]:
        cp = coupled_perturb(orig, feature, value)
        assert validate_perturbation(orig, cp.record).valid, feature


def test_missing_columns_are_tolerated():
    orig = consistent_flow().drop(labels=["Average Packet Size", "Down/Up Ratio"])
    cp = coupled_perturb(orig, "Total Fwd Packets", 6)
    assert "Average Packet Size" not in cp.record.index
    assert validate_perturbation(orig, cp.record).valid


def test_unknown_feature_raises():
    with pytest.raises(KeyError):
        coupled_perturb(consistent_flow(), "Not A Feature", 1.0)


def test_whole_number_columns_round_in_the_safe_direction():
    # Flow IAT Max is a whole number (rule T7); raising it to cover a mean of 600000.4
    # must round up, or the max would sit below the mean (rule T2)
    orig, cp, chk = _check("Flow IAT Mean", 600_000.4)
    assert cp.record["Flow IAT Max"] == 600_001
    assert chk.valid, chk.introduced
    orig, cp, chk = _check("Fwd IAT Total", 299_999.6)      # lowers Fwd IAT Max: must round down
    assert cp.record["Fwd IAT Total"] == 300_000            # target itself rounds (whole microseconds)
    assert cp.record["Fwd IAT Max"] <= cp.record["Fwd IAT Total"]
    assert chk.valid, chk.introduced


def test_feasible_always_means_rule_consistent():
    """Property: across random targets for every feature, the generator never marks a
    candidate feasible that the dependency rules then reject."""
    rng = np.random.RandomState(7)
    orig = consistent_flow()
    checked = 0
    for feature in orig.index:
        base = float(orig[feature])
        for _ in range(10):
            scale = max(abs(base), 1.0)
            value = float(rng.choice([0.0, base + rng.normal(0, 0.5 * scale), base * rng.uniform(0.1, 5)]))
            if feature in ("Total Fwd Packets", "Total Backward Packets", "Down/Up Ratio", "Destination Port"):
                value = float(max(0, round(value)))
            cp = coupled_perturb(orig, feature, value)
            if cp.feasible:
                chk = validate_perturbation(orig, cp.record)
                assert chk.valid, (feature, value, chk.introduced, cp.changed_features)
                checked += 1
    assert checked > 250
