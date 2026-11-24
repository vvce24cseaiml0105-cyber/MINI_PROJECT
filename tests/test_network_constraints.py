"""
Unit tests for network dependency validation (research plan, Phase 3).
"""

import numpy as np
import pandas as pd
import pytest

from src.network_constraints import (
    RULES, RULES_BY_ID, STATUS_FAIL, STATUS_NA, STATUS_PASS,
    evaluate_rules, validate_perturbation, rule_violation_report,
    feature_group, dependent_rules,
)


def consistent_flow() -> pd.Series:
    """A hand-built flow satisfying every rule.
    fwd packet sizes [60, 100, 120, 120], bwd [200, 400], duration 1 s."""
    F, B, LF, LB, dur = 4, 2, 400, 600, 1_000_000
    N = F + B
    first_fwd = 60                          # CICFlowMeter counts the first fwd packet twice
    pmean = (LF + LB + first_fwd) / (N + 1)
    return pd.Series({
        "Destination Port": 22,
        "Flow Duration": dur,
        "Total Fwd Packets": F, "Total Backward Packets": B,
        "Total Length of Fwd Packets": LF, "Total Length of Bwd Packets": LB,
        "Fwd Packet Length Max": 120, "Fwd Packet Length Min": 60,
        "Fwd Packet Length Mean": 100, "Fwd Packet Length Std": 28.28,
        "Bwd Packet Length Max": 400, "Bwd Packet Length Min": 200,
        "Bwd Packet Length Mean": 300, "Bwd Packet Length Std": 141.42,
        "Flow Bytes/s": (LF + LB) / (dur / 1e6), "Flow Packets/s": N / (dur / 1e6),
        "Fwd Packets/s": F / (dur / 1e6), "Bwd Packets/s": B / (dur / 1e6),
        "Flow IAT Mean": 200_000, "Flow IAT Std": 150_000, "Flow IAT Max": 500_000, "Flow IAT Min": 100,
        "Fwd IAT Total": 900_000, "Fwd IAT Mean": 300_000, "Fwd IAT Std": 200_000,
        "Fwd IAT Max": 500_000, "Fwd IAT Min": 100_000,
        "Bwd IAT Total": 400_000, "Bwd IAT Mean": 400_000, "Bwd IAT Std": 0,
        "Bwd IAT Max": 400_000, "Bwd IAT Min": 400_000,
        "Fwd Header Length": 128, "Bwd Header Length": 64,
        "Min Packet Length": 60, "Max Packet Length": 400,
        "Packet Length Mean": pmean, "Packet Length Std": 50.0, "Packet Length Variance": 2500.0,
        "Average Packet Size": pmean * (N + 1) / N,
        "Down/Up Ratio": np.floor(B / F),
        "Init_Win_bytes_forward": 29200, "Init_Win_bytes_backward": 227,
        "act_data_pkt_fwd": 2,
        "Active Mean": 0, "Active Std": 0, "Active Max": 0, "Active Min": 0,
        "Idle Mean": 0, "Idle Std": 0, "Idle Max": 0, "Idle Min": 0,
    }, dtype=float)


def with_(flow: pd.Series, **changes) -> pd.Series:
    out = flow.copy()
    for k, v in changes.items():
        out[k.replace("__", " ").replace("_SLASH_", "/")] = v
    return out


def status(flow) -> pd.Series:
    return evaluate_rules(flow).iloc[0]


# ---------- rule evaluation ----------

def test_consistent_flow_passes_every_rule():
    st = status(consistent_flow())
    assert set(st.unique()) <= {STATUS_PASS, STATUS_NA}
    assert (st == STATUS_PASS).sum() >= 25


def test_rule_ids_unique_and_columns_named():
    ids = [r.rule_id for r in RULES]
    assert len(ids) == len(set(ids))
    for r in RULES:
        assert r.columns and r.description and r.group


def test_float32_storage_does_not_break_identities():
    f32 = consistent_flow().astype(np.float32).astype(float)
    assert STATUS_FAIL not in set(status(f32).unique())


def test_missing_column_makes_rule_na_not_fail():
    flow = consistent_flow().drop(labels=["Average Packet Size"])
    st = status(flow)
    assert st["S9"] == STATUS_NA
    assert STATUS_FAIL not in set(st.unique())


def test_rate_rules_not_applicable_at_zero_duration():
    flow = with_(consistent_flow(), **{"Flow Duration": 0, "Flow Bytes/s": np.nan, "Flow Packets/s": np.nan})
    st = status(flow)
    assert all(st[r] == STATUS_NA for r in ("R1", "R2", "R3", "R4"))


def test_nonfinite_value_in_applicable_rule_fails():
    flow = with_(consistent_flow(), **{"Fwd Packet Length Mean": np.nan})
    assert status(flow)["S1"] == STATUS_FAIL
    assert status(flow)["S4"] == STATUS_FAIL


@pytest.mark.parametrize("changes, rule", [
    ({"Total Fwd Packets": 0}, "C1"),
    ({"Total Backward Packets": 1.5}, "C2"),
    ({"act_data_pkt_fwd": 9}, "C3"),
    ({"Fwd Packet Length Mean": 130}, "S1"),
    ({"Fwd Packet Length Mean": 101}, "S4"),
    ({"Max Packet Length": 500}, "S7"),
    ({"Min Packet Length": 50}, "S8"),
    ({"Average Packet Size": 150}, "S9"),
    ({"Packet Length Mean": 1000 / 7}, "S15"),          # implies a 0-byte first packet, below Fwd Min 60
    ({"Packet Length Mean": 1130 / 7}, "S15"),          # implies a 130-byte first packet, above Fwd Max 120
    ({"Packet Length Mean": (1060 + 0.5) / 7}, "S15"),  # implies a fractional first packet
    ({"Total Length of Fwd Packets": 400.5}, "S13"),
    ({"Flow Duration": 1_000_000.5}, "T7"),
    ({"Packet Length Variance": 2600}, "S10"),
    ({"Fwd Header Length": -5}, "S12"),
    ({"Flow Duration": -1}, "T1"),
    ({"Flow IAT Min": 300_000}, "T2"),
    ({"Fwd IAT Max": 950_000}, "T3"),
    ({"Active Min": 5}, "T6"),
    ({"Flow Bytes/s": 1100}, "R1"),
    ({"Fwd Packets/s": 5}, "R3"),
    ({"Down/Up Ratio": 1}, "D1"),
    ({"Destination Port": 70000}, "P1"),
    ({"Init_Win_bytes_forward": -2}, "W1"),
])
def test_each_rule_detects_its_violation(changes, rule):
    flow = consistent_flow()
    for k, v in changes.items():
        flow[k] = v
    assert status(flow)[rule] == STATUS_FAIL


def test_single_packet_direction_rules():
    flow = consistent_flow()
    flow["Total Backward Packets"] = 1          # one bwd packet, but min 200 != max 400 != bytes 600
    st = status(flow)
    assert st["S14"] == STATUS_FAIL
    assert st["S11"] == STATUS_FAIL              # bwd std must be 0
    assert st["T5"] == STATUS_FAIL               # bwd IAT must be 0


def test_min_packet_equals_fwd_min_without_bwd():
    flow = consistent_flow()
    for c in ["Total Backward Packets", "Total Length of Bwd Packets", "Bwd Packet Length Max",
              "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std"]:
        flow[c] = 0
    flow["Min Packet Length"] = 0                # should equal Fwd Min (60) when there is no bwd traffic
    assert status(flow)["S8"] == STATUS_FAIL


def test_bwd_stats_must_be_zero_without_bwd_packets():
    flow = with_(consistent_flow(), **{"Total Backward Packets": 0})
    assert status(flow)["S3"] == STATUS_FAIL
    assert status(flow)["S2"] == STATUS_NA


def test_rounded_large_values_tolerated():
    # CSV stores values >= 1e7 to ~3 significant figures: 3214.1675**2 = 10,330,873 -> "10300000.0"
    flow = with_(consistent_flow(), **{"Packet Length Std": 3214.167532, "Packet Length Variance": 10_300_000.0})
    assert status(flow)["S10"] == STATUS_PASS
    flow["Packet Length Variance"] = 11_000_000.0     # 6% off: a real violation
    assert status(flow)["S10"] == STATUS_FAIL


def test_small_values_keep_strict_tolerance():
    flow = with_(consistent_flow(), **{"Flow Bytes/s": 1000 * 1.003})   # 0.3% off, small magnitude
    assert status(flow)["R1"] == STATUS_FAIL


def test_vectorised_over_rows():
    df = pd.DataFrame([consistent_flow(), with_(consistent_flow(), **{"Flow Duration": -1})])
    st = evaluate_rules(df)
    assert st.shape == (2, len(RULES))
    assert st.loc[0, "T1"] == STATUS_PASS and st.loc[1, "T1"] == STATUS_FAIL


# ---------- differential validation ----------

def test_independent_feature_perturbation_is_valid():
    orig = consistent_flow()
    chk = validate_perturbation(orig, with_(orig, **{"Destination Port": 21}))
    assert chk.valid and chk.introduced == [] and chk.reason() == "Valid"


def test_duration_change_alone_breaks_rate_rules():
    orig = consistent_flow()
    chk = validate_perturbation(orig, with_(orig, **{"Flow Duration": 2_000_000}))
    assert not chk.valid
    assert {"R1", "R2", "R3", "R4"} <= set(chk.introduced)
    assert "R2" in chk.reason()


def test_duration_change_with_recomputed_rates_is_valid():
    orig = consistent_flow()
    pert = with_(orig, **{"Flow Duration": 2_000_000})
    for col, num in [("Flow Bytes/s", 1000), ("Flow Packets/s", 6), ("Fwd Packets/s", 4), ("Bwd Packets/s", 2)]:
        pert[col] = num / 2.0
    assert validate_perturbation(orig, pert).valid


def test_pre_existing_violation_not_blamed_on_perturbation():
    orig = with_(consistent_flow(), **{"Flow Duration": -1})      # dataset artefact
    orig_status = status(orig)
    assert orig_status["T1"] == STATUS_FAIL
    chk = validate_perturbation(orig, with_(orig, **{"Destination Port": 80}))
    assert chk.valid
    assert "T1" in chk.pre_existing


def test_dict_and_frame_inputs_accepted():
    d = consistent_flow().to_dict()
    assert validate_perturbation(d, d).valid
    assert validate_perturbation(pd.DataFrame([d]), pd.DataFrame([d])).valid


# ---------- reporting and grouping ----------

def test_violation_report_counts_and_labels():
    df = pd.DataFrame([consistent_flow(), with_(consistent_flow(), **{"Flow Duration": -1}), consistent_flow()])
    rep = rule_violation_report(df, pd.Series(["BENIGN", "BENIGN", "FTP-Patator"])).set_index("rule_id")
    assert rep.loc["T1", "violations"] == 1
    assert rep.loc["T1", "applicable"] == 3
    assert rep.loc["T1", "violations_by_label"] == {"BENIGN": 1, "FTP-Patator": 0}
    assert rep.loc["P1", "violations"] == 0


@pytest.mark.parametrize("name, group", [
    ("Flow Duration", "timing"), ("Fwd IAT Mean", "timing"), ("Idle Max", "timing"),
    ("Flow Bytes/s", "rate"), ("Bwd Packets/s", "rate"),
    ("Total Fwd Packets", "count"), ("act_data_pkt_fwd", "count"),
    ("Fwd Packet Length Max", "size"), ("Average Packet Size", "size"), ("Total Length of Bwd Packets", "size"),
    ("PSH Flag Count", "flags"), ("Fwd PSH Flags", "flags"),
    ("Fwd Header Length", "header"), ("Init_Win_bytes_forward", "window"),
    ("Down/Up Ratio", "ratio"), ("Destination Port", "port"), ("Fwd Avg Bulk Rate", "bulk"),
    ("Something Else", "other"),
])
def test_feature_groups(name, group):
    assert feature_group(name) == group


def test_dependent_rules():
    assert {"T1", "R1", "R2", "R3", "R4"} <= set(dependent_rules("Flow Duration"))
    assert dependent_rules("Destination Port") == ["P1"]
    assert dependent_rules("Flow IAT Std") == []
