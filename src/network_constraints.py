"""
Network dependency validation for CICFlowMeter / CICIDS2017 flow features
(research plan, Phase 3: "enhanced" dependency checks).

The existing per-feature domain checks (src/validation.py, "basic" level) only look at the
perturbed feature on its own. This module checks the whole perturbed flow against
cross-feature relationships that CICFlowMeter's feature definitions imply.

How the rules were chosen
-------------------------
Every rule below was tested against all 445,909 unperturbed flows in
Tuesday-WorkingHours.pcap_ISCX.csv (at float64 and at the pipeline's float32 precision).
Rules are kept only if real flows satisfy them; the per-rule violation counts are in
RULE_EVIDENCE. Relationships that real flows do NOT satisfy were excluded, even where a
textbook definition suggests them:

  - Packet Length Mean == (fwd bytes + bwd bytes) / packets      violated in 72% of flows.
    CICFlowMeter counts the first forward packet twice in the flow-wide length statistics:
    Packet Length Mean * (N + 1) - total bytes is always a whole number of bytes within
    [Fwd Min, Fwd Max] (rule S15; 100% of flows whose byte totals are below 1e7, on all four
    days checked), and Average Packet Size == Packet Length Mean * (N + 1) / N (rule S9).
    Packet Length Mean == bytes / (N + 1) therefore only holds when that first packet
    carries no payload (about half of flows).
  - Flow IAT Mean == Duration / (N - 1)                           violated in 1.9%
  - Fwd/Bwd IAT Total <= Flow Duration                            violated in 4.6% / 1.9%
  - Fwd/Bwd IAT Mean == IAT Total / (count - 1)                   violated in 14% / 19%
  - Flow IAT Max <= Flow Duration, Flow IAT Min >= 0              violated in 0.39% / 0.11%
  - Fwd Header Length >= 20 * Total Fwd Packets                   violated in 0.09%
These presumably reflect CICFlowMeter's flow-timeout / activity bookkeeping; they cannot be
used as hard constraints.

Non-integer values >= 1e7 are stored with only ~3 significant figures in the CSVs
(e.g. Flow Bytes/s 10300000.0, Packet Length Variance 16800000.0), an error of up to ~0.5%.
Every identity therefore uses a 0.6% relative tolerance whenever either side is >= 1e7.
Without this, Variance == Std**2 fails in 7% of Friday-DDoS flows and Flow Bytes/s fails in
1.35% of Tuesday flows; with it, both hold exactly.

Differential validation
-----------------------
A perturbation is rejected only for rules that hold on the ORIGINAL flow and fail on the
PERTURBED flow. Rules already violated by the original (dataset artefacts such as negative
durations, or rates imputed for zero-duration flows) are reported as pre-existing and do
not count against the perturbation.

Passing these checks shows consistency with the CSV-level feature definitions only. It does
not prove that a packet sequence producing the perturbed flow exists.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Relative tolerance for identities, sized for float32 storage of the features.
RTOL = 1e-4
ATOL = 1e-6
# Values at or above this magnitude are stored with ~3 significant figures in the CSV...
ROUNDED_MAGNITUDE = 1e7
# ...so comparisons involving them use this relative tolerance.
RTOL_ROUNDED = 6e-3

STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_NA = "na"   # rule not applicable to this flow, or a required column is absent


# ---------------------------------------------------------------------------
# Column names (CICIDS2017 CSV, after whitespace normalisation)
# ---------------------------------------------------------------------------
DUR = "Flow Duration"
F, B = "Total Fwd Packets", "Total Backward Packets"
LF, LB = "Total Length of Fwd Packets", "Total Length of Bwd Packets"
FMAX, FMIN, FMEAN, FSTD = ("Fwd Packet Length Max", "Fwd Packet Length Min",
                           "Fwd Packet Length Mean", "Fwd Packet Length Std")
BMAX, BMIN, BMEAN, BSTD = ("Bwd Packet Length Max", "Bwd Packet Length Min",
                           "Bwd Packet Length Mean", "Bwd Packet Length Std")
PMAX, PMIN, PMEAN, PSTD, PVAR = ("Max Packet Length", "Min Packet Length", "Packet Length Mean",
                                 "Packet Length Std", "Packet Length Variance")
AVG_SIZE = "Average Packet Size"
BYTES_S, PKTS_S, FPKTS_S, BPKTS_S = "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"
DOWN_UP = "Down/Up Ratio"
ACT_DATA = "act_data_pkt_fwd"


# ---------------------------------------------------------------------------
# Rule machinery (vectorised: works on a DataFrame of any number of rows)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    rule_id: str
    group: str            # "count", "size", "timing", "rate", "ratio", "header", "port", "window"
    description: str
    columns: Tuple[str, ...]
    # (frame) -> (applicable mask, ok mask); only called when every column is present
    check: Callable[[pd.DataFrame], Tuple[np.ndarray, np.ndarray]] = field(repr=False)


def _v(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=float)


def _all(df: pd.DataFrame) -> np.ndarray:
    return np.ones(len(df), dtype=bool)


def _effective_rtol(a, b, rtol) -> np.ndarray:
    big = np.maximum(np.abs(a), np.abs(b)) >= ROUNDED_MAGNITUDE
    return np.where(big, max(rtol, RTOL_ROUNDED), rtol)


def _close(a, b, rtol=RTOL, atol=ATOL) -> np.ndarray:
    """|a - b| <= atol + rtol*|b|, with a looser rtol for values stored rounded (>= 1e7)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.abs(a - b) <= atol + _effective_rtol(a, b, rtol) * np.abs(b)


def _le(a, b, rtol=RTOL, atol=ATOL) -> np.ndarray:
    """a <= b, allowing float32 and CSV rounding slack."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = np.maximum(np.abs(a), np.abs(b))
    return a <= b + _effective_rtol(a, b, rtol) * scale + atol


def _is_int(a) -> np.ndarray:
    return np.isfinite(a) & (np.abs(a - np.round(a)) <= ATOL)


def _ordered(lo, mid, hi) -> np.ndarray:
    return _le(lo, mid) & _le(mid, hi)


def _safe_div(a, b) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / np.where(b == 0, 1, b), np.nan)


def implied_first_packet_length(d: pd.DataFrame) -> np.ndarray:
    """Packet Length Mean * (N + 1) - total bytes: the length CICFlowMeter double-counts."""
    n = _v(d, F) + _v(d, B)
    return _v(d, PMEAN) * (n + 1) - (_v(d, LF) + _v(d, LB))


def _first_packet_ok(d: pd.DataFrame) -> np.ndarray:
    scaled = np.abs(_v(d, PMEAN) * (_v(d, F) + _v(d, B) + 1))
    # float32 storage of Packet Length Mean, and ~3 significant figures for values >= 1e7
    tol = 0.01 + 3e-7 * scaled + np.where(scaled >= ROUNDED_MAGNITUDE, RTOL_ROUNDED * scaled, 0.0)
    x = implied_first_packet_length(d)
    return ((np.abs(x - np.round(x)) <= tol)
            & (x >= _v(d, FMIN) - tol) & (x <= _v(d, FMAX) + tol))


def _rate_rule(numer: Callable[[pd.DataFrame], np.ndarray], rate_col: str, rtol: float):
    def check(df):
        dur = _v(df, DUR)
        rate = _v(df, rate_col)
        expected = _safe_div(numer(df), dur / 1e6)
        app = dur > 0
        return app, _close(rate, expected, rtol=rtol, atol=1e-2)
    return check


RULES: List[Rule] = [
    # ---- packet counts
    Rule("C1", "count", "Total Fwd Packets is an integer >= 1", (F,),
         lambda d: (_all(d), _is_int(_v(d, F)) & (_v(d, F) >= 1))),
    Rule("C2", "count", "Total Backward Packets is an integer >= 0", (B,),
         lambda d: (_all(d), _is_int(_v(d, B)) & (_v(d, B) >= 0))),
    Rule("C3", "count", "act_data_pkt_fwd is an integer in [0, Total Fwd Packets]", (ACT_DATA, F),
         lambda d: (_all(d), _is_int(_v(d, ACT_DATA)) & (_v(d, ACT_DATA) >= 0)
                    & (_v(d, ACT_DATA) <= _v(d, F)))),

    # ---- packet sizes (bytes)
    Rule("S1", "size", "Fwd packet length Min <= Mean <= Max", (FMIN, FMEAN, FMAX),
         lambda d: (_all(d), _ordered(_v(d, FMIN), _v(d, FMEAN), _v(d, FMAX)))),
    Rule("S2", "size", "Bwd packet length Min <= Mean <= Max (when bwd packets > 0)", (B, BMIN, BMEAN, BMAX),
         lambda d: (_v(d, B) > 0, _ordered(_v(d, BMIN), _v(d, BMEAN), _v(d, BMAX)))),
    Rule("S3", "size", "Bwd length statistics and bytes are 0 when there are no bwd packets",
         (B, LB, BMAX, BMIN, BMEAN, BSTD),
         lambda d: (_v(d, B) == 0, (_v(d, LB) == 0) & (_v(d, BMAX) == 0) & (_v(d, BMIN) == 0)
                    & (_v(d, BMEAN) == 0) & (_v(d, BSTD) == 0))),
    Rule("S4", "size", "Fwd Packet Length Mean == fwd bytes / fwd packets", (FMEAN, LF, F),
         lambda d: (_v(d, F) > 0, _close(_v(d, FMEAN), _safe_div(_v(d, LF), _v(d, F)), atol=1e-3))),
    Rule("S5", "size", "Bwd Packet Length Mean == bwd bytes / bwd packets", (BMEAN, LB, B),
         lambda d: (_v(d, B) > 0, _close(_v(d, BMEAN), _safe_div(_v(d, LB), _v(d, B)), atol=1e-3))),
    Rule("S6", "size", "Min * count <= total bytes <= Max * count, for fwd and bwd",
         (F, B, LF, LB, FMIN, FMAX, BMIN, BMAX),
         lambda d: (_all(d),
                    _le(_v(d, FMIN) * _v(d, F), _v(d, LF)) & _le(_v(d, LF), _v(d, FMAX) * _v(d, F))
                    & _le(_v(d, BMIN) * _v(d, B), _v(d, LB)) & _le(_v(d, LB), _v(d, BMAX) * _v(d, B)))),
    Rule("S7", "size", "Max Packet Length == max(Fwd Max, Bwd Max)", (PMAX, FMAX, BMAX),
         lambda d: (_all(d), _close(_v(d, PMAX), np.maximum(_v(d, FMAX), _v(d, BMAX))))),
    Rule("S8", "size", "Min Packet Length == min(Fwd Min, Bwd Min) (== Fwd Min when there are no bwd "
         "packets); Min <= Packet Length Mean <= Max", (B, PMIN, PMAX, PMEAN, FMIN, BMIN),
         lambda d: (_all(d),
                    np.where(_v(d, B) > 0, _close(_v(d, PMIN), np.minimum(_v(d, FMIN), _v(d, BMIN))),
                             _close(_v(d, PMIN), _v(d, FMIN)))
                    & _ordered(_v(d, PMIN), _v(d, PMEAN), _v(d, PMAX)))),
    Rule("S9", "size", "Average Packet Size == Packet Length Mean * (N + 1) / N  (CICFlowMeter convention)",
         (AVG_SIZE, PMEAN, F, B),
         lambda d: (_all(d), _close(_v(d, AVG_SIZE),
                                    _v(d, PMEAN) * _safe_div(_v(d, F) + _v(d, B) + 1, _v(d, F) + _v(d, B)),
                                    atol=1e-3))),
    Rule("S15", "size", "Packet Length Mean * (N + 1) - total bytes is a whole number of bytes within "
         "[Fwd Min, Fwd Max]  (CICFlowMeter counts the first fwd packet twice)",
         (PMEAN, F, B, LF, LB, FMIN, FMAX),
         lambda d: (_all(d), _first_packet_ok(d))),
    Rule("S10", "size", "Packet Length Variance == Packet Length Std ** 2", (PVAR, PSTD),
         lambda d: (_all(d), _close(_v(d, PVAR), _v(d, PSTD) ** 2, atol=1e-2))),
    Rule("S11", "size", "Packet Length Std of a direction == 0 when it has at most one packet",
         (F, B, FSTD, BSTD),
         lambda d: ((_v(d, F) <= 1) | (_v(d, B) <= 1),
                    np.where(_v(d, F) <= 1, _v(d, FSTD) == 0, True)
                    & np.where(_v(d, B) <= 1, _v(d, BSTD) == 0, True))),
    Rule("S12", "header", "Fwd and Bwd Header Length are integers >= 0", ("Fwd Header Length", "Bwd Header Length"),
         lambda d: (_all(d), _is_int(_v(d, "Fwd Header Length")) & (_v(d, "Fwd Header Length") >= 0)
                    & _is_int(_v(d, "Bwd Header Length")) & (_v(d, "Bwd Header Length") >= 0))),
    Rule("S13", "size", "Byte totals and min/max packet lengths are whole numbers of bytes",
         (LF, LB, FMAX, FMIN, BMAX, BMIN, PMAX, PMIN),
         lambda d: (_all(d), np.logical_and.reduce([_is_int(_v(d, c)) for c in
                                                   (LF, LB, FMAX, FMIN, BMAX, BMIN, PMAX, PMIN)]))),
    Rule("S14", "size", "A direction with exactly one packet has Min == Max == its byte total",
         (F, B, LF, LB, FMIN, FMAX, BMIN, BMAX),
         lambda d: ((_v(d, F) == 1) | (_v(d, B) == 1),
                    np.where(_v(d, F) == 1, (_v(d, FMIN) == _v(d, FMAX)) & (_v(d, FMAX) == _v(d, LF)), True)
                    & np.where(_v(d, B) == 1, (_v(d, BMIN) == _v(d, BMAX)) & (_v(d, BMAX) == _v(d, LB)), True))),

    # ---- timing (microseconds)
    Rule("T1", "timing", "Flow Duration >= 0", (DUR,),
         lambda d: (_all(d), _v(d, DUR) >= 0)),
    Rule("T7", "timing", "Flow Duration, Fwd IAT Total and Flow IAT Max are whole microseconds",
         (DUR, "Fwd IAT Total", "Flow IAT Max"),
         lambda d: (_all(d), _is_int(_v(d, DUR)) & _is_int(_v(d, "Fwd IAT Total"))
                    & _is_int(_v(d, "Flow IAT Max")))),
    Rule("T2", "timing", "Flow IAT Min <= Mean <= Max", ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max"),
         lambda d: (_all(d), _ordered(_v(d, "Flow IAT Min"), _v(d, "Flow IAT Mean"), _v(d, "Flow IAT Max")))),
    Rule("T3", "timing", "Fwd IAT Min <= Mean <= Max <= Total (when fwd packets >= 2)",
         (F, "Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max", "Fwd IAT Total"),
         lambda d: (_v(d, F) >= 2, _ordered(_v(d, "Fwd IAT Min"), _v(d, "Fwd IAT Mean"), _v(d, "Fwd IAT Max"))
                    & _le(_v(d, "Fwd IAT Max"), _v(d, "Fwd IAT Total")))),
    Rule("T4", "timing", "Bwd IAT Min <= Mean <= Max <= Total (when bwd packets >= 2)",
         (B, "Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max", "Bwd IAT Total"),
         lambda d: (_v(d, B) >= 2, _ordered(_v(d, "Bwd IAT Min"), _v(d, "Bwd IAT Mean"), _v(d, "Bwd IAT Max"))
                    & _le(_v(d, "Bwd IAT Max"), _v(d, "Bwd IAT Total")))),
    Rule("T5", "timing", "IAT Total and Max of a direction are 0 when it has at most one packet",
         (F, B, "Fwd IAT Total", "Fwd IAT Max", "Bwd IAT Total", "Bwd IAT Max"),
         lambda d: ((_v(d, F) <= 1) | (_v(d, B) <= 1),
                    np.where(_v(d, F) <= 1, (_v(d, "Fwd IAT Total") == 0) & (_v(d, "Fwd IAT Max") == 0), True)
                    & np.where(_v(d, B) <= 1, (_v(d, "Bwd IAT Total") == 0) & (_v(d, "Bwd IAT Max") == 0), True))),
    Rule("T6", "timing", "Active Min <= Mean <= Max and Idle Min <= Mean <= Max",
         ("Active Min", "Active Mean", "Active Max", "Idle Min", "Idle Mean", "Idle Max"),
         lambda d: (_all(d), _ordered(_v(d, "Active Min"), _v(d, "Active Mean"), _v(d, "Active Max"))
                    & _ordered(_v(d, "Idle Min"), _v(d, "Idle Mean"), _v(d, "Idle Max")))),

    # ---- rates (per second; duration in microseconds). Not applicable when duration == 0.
    Rule("R1", "rate", "Flow Bytes/s == (fwd + bwd bytes) / duration",
         (BYTES_S, LF, LB, DUR), _rate_rule(lambda d: _v(d, LF) + _v(d, LB), BYTES_S, RTOL)),
    Rule("R2", "rate", "Flow Packets/s == (fwd + bwd packets) / duration", (PKTS_S, F, B, DUR),
         _rate_rule(lambda d: _v(d, F) + _v(d, B), PKTS_S, RTOL)),
    Rule("R3", "rate", "Fwd Packets/s == fwd packets / duration", (FPKTS_S, F, DUR),
         _rate_rule(lambda d: _v(d, F), FPKTS_S, RTOL)),
    Rule("R4", "rate", "Bwd Packets/s == bwd packets / duration", (BPKTS_S, B, DUR),
         _rate_rule(lambda d: _v(d, B), BPKTS_S, RTOL)),

    # ---- ratios and identifiers
    Rule("D1", "ratio", "Down/Up Ratio == floor(bwd packets / fwd packets)", (DOWN_UP, F, B),
         lambda d: (_v(d, F) > 0, _v(d, DOWN_UP) == np.floor(_safe_div(_v(d, B), _v(d, F))))),
    Rule("P1", "port", "Destination Port is an integer in [0, 65535]", ("Destination Port",),
         lambda d: (_all(d), _is_int(_v(d, "Destination Port")) & (_v(d, "Destination Port") >= 0)
                    & (_v(d, "Destination Port") <= 65535))),
    Rule("W1", "window", "Init_Win_bytes forward/backward are integers >= -1 (-1 = not observed)",
         ("Init_Win_bytes_forward", "Init_Win_bytes_backward"),
         lambda d: (_all(d), _is_int(_v(d, "Init_Win_bytes_forward")) & (_v(d, "Init_Win_bytes_forward") >= -1)
                    & _is_int(_v(d, "Init_Win_bytes_backward")) & (_v(d, "Init_Win_bytes_backward") >= -1))),
]

RULES_BY_ID: Dict[str, Rule] = {r.rule_id: r for r in RULES}

# Rules were selected on Tuesday and then checked on three held-out days. Kept rules that
# real, unperturbed flows ever violate (counts at the pipeline's float32 precision):
#   Tuesday (445,909 flows):   S5 34, R1 34, S12 11, T1 17                  - all BENIGN
#   Wednesday, Thursday-WebAttacks, Friday-DDoS: S5/R1/S12/T1 <= 0.02% each, all BENIGN;
#   T3 one flow each on Wednesday and Friday-DDoS.
# Every other kept rule: 0 violations on all four days. Regenerate with rule_violation_report().
RULE_EVIDENCE: Dict[str, str] = {
    "S5": "rare (<= 0.02%) violations in BENIGN flows",
    "R1": "same violation counts as S5 on every day (34/39/27), consistent with an inconsistent "
          "bwd byte total in those BENIGN flows",
    "S12": "negative header lengths in a few BENIGN flows",
    "T1": "negative flow durations in a few BENIGN flows (known CICIDS2017 artefact)",
    "T3": "one violating flow on each of Wednesday and Friday-DDoS",
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _as_frame(flow) -> pd.DataFrame:
    if isinstance(flow, pd.DataFrame):
        return flow
    if isinstance(flow, pd.Series):
        return flow.to_frame().T
    if isinstance(flow, dict):
        return pd.DataFrame([flow])
    raise TypeError(f"Unsupported flow type {type(flow)}")


def evaluate_rules(flows, rules: Sequence[Rule] = RULES) -> pd.DataFrame:
    """
    Status of every rule for every flow: a DataFrame (rows = flows, columns = rule ids)
    holding "pass", "fail" or "na". A rule is "na" when a required column is absent
    (e.g. dropped by preprocessing) or the rule does not apply to that flow.
    Non-finite inputs to an applicable rule count as "fail".
    """
    df = _as_frame(flows)
    out = {}
    for rule in rules:
        if any(c not in df.columns for c in rule.columns):
            out[rule.rule_id] = np.full(len(df), STATUS_NA, dtype=object)
            continue
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            app, ok = rule.check(df)
        app = np.asarray(app, dtype=bool)
        ok = np.asarray(ok, dtype=bool)
        out[rule.rule_id] = np.where(~app, STATUS_NA, np.where(ok, STATUS_PASS, STATUS_FAIL)).astype(object)
    return pd.DataFrame(out, index=df.index)


@dataclass
class DependencyCheck:
    """Outcome of differential validation for one perturbed flow."""
    valid: bool
    introduced: List[str]      # rules that held on the original and fail on the perturbed flow
    pre_existing: List[str]    # rules already failing on the original flow
    not_checked: List[str]     # rules not applicable to the perturbed flow or missing columns

    def reason(self) -> str:
        if self.valid:
            return "Valid"
        parts = [f"{rid} ({RULES_BY_ID[rid].description})" for rid in self.introduced]
        return "Dependency violation: " + "; ".join(parts)


def validate_perturbation(original, perturbed, rules: Sequence[Rule] = RULES,
                          original_status: Optional[pd.Series] = None) -> DependencyCheck:
    """
    Differential dependency validation of one perturbed flow against its original.
    Rejects only failures the perturbation introduced. Pass `original_status`
    (evaluate_rules(original).iloc[0]) to avoid re-evaluating the original per candidate.
    """
    orig = original_status if original_status is not None else evaluate_rules(original, rules).iloc[0]
    pert = evaluate_rules(perturbed, rules).iloc[0]
    introduced = [rid for rid in pert.index if pert[rid] == STATUS_FAIL and orig[rid] != STATUS_FAIL]
    pre_existing = [rid for rid in orig.index if orig[rid] == STATUS_FAIL]
    not_checked = [rid for rid in pert.index if pert[rid] == STATUS_NA]
    return DependencyCheck(valid=not introduced, introduced=introduced,
                           pre_existing=pre_existing, not_checked=not_checked)


def rule_violation_report(flows: pd.DataFrame, labels: Optional[pd.Series] = None,
                          rules: Sequence[Rule] = RULES) -> pd.DataFrame:
    """Per-rule applicability and violation counts over a dataset (for documenting rules)."""
    status = evaluate_rules(flows, rules)
    rows = []
    for rule in rules:
        s = status[rule.rule_id]
        n_app = int((s != STATUS_NA).sum())
        n_fail = int((s == STATUS_FAIL).sum())
        row = {
            "rule_id": rule.rule_id, "group": rule.group, "description": rule.description,
            "applicable": n_app, "violations": n_fail,
            "violation_rate": (n_fail / n_app) if n_app else None,
        }
        if labels is not None:
            lab = pd.Series(labels).reset_index(drop=True).astype(str).values
            fails = (s == STATUS_FAIL).to_numpy()
            row["violations_by_label"] = {k: int((fails & (lab == k)).sum()) for k in np.unique(lab)}
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature groups (RQ3)
# ---------------------------------------------------------------------------
_GROUP_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("rate", ("/s",)),
    ("timing", ("Duration", "IAT", "Active", "Idle")),
    ("flags", ("Flag", "Flags")),
    ("header", ("Header Length",)),
    ("window", ("Init_Win",)),
    ("bulk", ("Bulk",)),
    ("ratio", ("Down/Up",)),
    ("port", ("Port",)),
    ("count", ("Total Fwd Packets", "Total Backward Packets", "Subflow Fwd Packets",
               "Subflow Bwd Packets", "act_data_pkt_fwd")),
    ("size", ("Length", "Packet Size", "Segment Size", "Subflow Fwd Bytes", "Subflow Bwd Bytes",
              "min_seg_size")),
]


def feature_group(feature_name: str) -> str:
    """Assigns a CICIDS2017 feature to a group: timing, size, rate, count, flags, header,
    window, bulk, ratio, port; 'other' if none match."""
    name = " ".join(str(feature_name).split())
    for group, patterns in _GROUP_PATTERNS:
        if any(p in name for p in patterns):
            return group
    return "other"


def dependent_rules(feature_name: str, rules: Sequence[Rule] = RULES) -> List[str]:
    """Rule ids that read the given feature (i.e. can be broken by perturbing it alone)."""
    name = " ".join(str(feature_name).split())
    return [r.rule_id for r in rules if name in r.columns]
