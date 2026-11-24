"""
Dependency-preserving ("coupled") perturbation for CICFlowMeter flow features.

A single-feature perturbation changes one column and leaves everything that depends on it
untouched, so it almost never satisfies the dependency rules in src/network_constraints.py
(on Tuesday test records: ~0% for rate and count features, ~19% for size features).

A coupled perturbation sets the target feature to the candidate value and then adjusts the
flow so it stays consistent:

  * Root quantities (packet counts, byte totals, min/max packet lengths, duration) are
    changed directly, or solved for when the target is derived from them. For example a
    new Flow Packets/s is reached by changing Flow Duration; a new Fwd Packet Length Mean
    by changing the fwd byte total.
  * Every derived feature that depends on a changed root is then recomputed with the
    CICFlowMeter conventions verified in network_constraints (means, flow-wide min/max,
    Packet Length Mean with the double-counted first fwd packet, Average Packet Size,
    the four rates, Down/Up Ratio).
  * Changing a packet count keeps that direction's mean packet size; changing a byte total
    keeps the packet count and widens that direction's min/max only if the new mean falls
    outside them; a direction reduced to one packet gets Min == Max == bytes, Std 0, IAT 0.
  * Timing min/mean/max(/total) groups are kept ordered by moving neighbours only as far as
    needed.

Limits, recorded rather than hidden:
  * Second-order statistics with no verified formula (packet-length and IAT standard
    deviations, Active/Idle statistics other than ordering, header lengths, flags) are left
    unchanged unless they are the target.
  * Some targets cannot be reached consistently (e.g. a Fwd Packet Length Max below the
    current fwd mean without changing bytes). The candidate is still produced with the target
    set, marked `feasible=False` with a note, and the dependency check then rejects it.
  * Consistency with the CSV-level definitions does not prove a packet sequence exists.

Every result lists exactly which other features were changed, so the size of the
modification can be reported next to single-feature perturbations.
"""

from dataclasses import dataclass, field
from math import floor, sqrt
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from src.network_constraints import (
    DUR, F, B, LF, LB, FMAX, FMIN, FMEAN, FSTD, BMAX, BMIN, BMEAN, BSTD,
    PMAX, PMIN, PMEAN, PSTD, PVAR, AVG_SIZE, BYTES_S, PKTS_S, FPKTS_S, BPKTS_S, DOWN_UP, ACT_DATA,
)

FWD_IAT = ("Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max", "Fwd IAT Total")
BWD_IAT = ("Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max", "Bwd IAT Total")
FLOW_IAT = ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max", None)
ACTIVE = ("Active Min", "Active Mean", "Active Max", None)
IDLE = ("Idle Min", "Idle Mean", "Idle Max", None)
ORDERED_GROUPS = (FLOW_IAT, FWD_IAT, BWD_IAT, ACTIVE, IDLE)
# Columns that are always whole numbers in the CICIDS2017 CSVs (rules S13, T7)
INTEGER_COLUMNS = {DUR, F, B, LF, LB, FMAX, FMIN, BMAX, BMIN, PMAX, PMIN, ACT_DATA,
                   "Fwd IAT Total", "Flow IAT Max", DOWN_UP,
                   "Fwd Header Length", "Bwd Header Length", "Destination Port",
                   "Init_Win_bytes_forward", "Init_Win_bytes_backward"}
# Domain limits of features the generator does not couple (rules S12, P1, W1)
_DOMAIN_LIMITS = {
    "Fwd Header Length": (0, None), "Bwd Header Length": (0, None),
    "Destination Port": (0, 65535),
    "Init_Win_bytes_forward": (-1, None), "Init_Win_bytes_backward": (-1, None),
}

METHOD_INDEPENDENT = "independent"


@dataclass
class CoupledPerturbation:
    record: pd.Series
    target_feature: str
    requested_value: float
    realized_value: float
    method: str
    changed_features: List[str] = field(default_factory=list)   # excluding the target
    feasible: bool = True
    note: str = ""


class _Flow:
    """Mutable view of one flow that tracks which columns changed."""

    def __init__(self, record: pd.Series):
        self.v: Dict[str, float] = {k: float(x) for k, x in record.items()}
        self.changed: Set[str] = set()
        self.feasible = True
        self.notes: List[str] = []

    def has(self, *cols) -> bool:
        return all(c in self.v for c in cols)

    def get(self, col: str, default: float = 0.0) -> float:
        return self.v.get(col, default)

    def set(self, col: str, value: float) -> None:
        if col not in self.v:
            return
        value = float(value)
        if col in INTEGER_COLUMNS and np.isfinite(value):
            value = float(round(value))
        if value != self.v[col]:
            self.v[col] = value
            self.changed.add(col)

    def infeasible(self, note: str) -> None:
        self.feasible = False
        self.notes.append(note)


# ---------------------------------------------------------------------------
# Root adjustments
# ---------------------------------------------------------------------------
def _zero_direction_iat(fl: _Flow, group) -> None:
    for c in group:
        if c:
            fl.set(c, 0.0)
    std = group[0].replace("Min", "Std")
    fl.set(std, 0.0)


def _set_fwd_count(fl: _Flow, n: float) -> None:
    n = float(round(n))
    if n < 1:
        fl.infeasible("a flow needs at least one fwd packet")
        fl.set(F, n)
        return
    mean = fl.get(FMEAN)
    total = round(mean * n)
    fl.set(F, n)
    fl.set(LF, total)
    if n == 1:
        fl.set(FMIN, total)
        fl.set(FMAX, total)
        fl.set(FSTD, 0.0)
        _zero_direction_iat(fl, FWD_IAT)
    if fl.get(ACT_DATA) > n:
        fl.set(ACT_DATA, n)


def _set_bwd_count(fl: _Flow, n: float) -> None:
    n = float(round(n))
    if n < 0:
        fl.infeasible("bwd packet count cannot be negative")
        fl.set(B, n)
        return
    had_bwd = fl.get(B) > 0
    fl.set(B, n)
    if n == 0 or not had_bwd:
        # no bwd packets, or bwd packets added to a flow that had none: zero-payload packets
        for c in (LB, BMIN, BMAX, BSTD):
            fl.set(c, 0.0)
        if n <= 1:
            _zero_direction_iat(fl, BWD_IAT)
        return
    total = round(fl.get(BMEAN) * n)
    fl.set(LB, total)
    if n == 1:
        fl.set(BMIN, total)
        fl.set(BMAX, total)
        fl.set(BSTD, 0.0)
        _zero_direction_iat(fl, BWD_IAT)


def _set_dir_bytes(fl: _Flow, total: float, fwd: bool) -> None:
    count_col, bytes_col, min_col, max_col = (F, LF, FMIN, FMAX) if fwd else (B, LB, BMIN, BMAX)
    total = float(round(total))
    n = fl.get(count_col)
    if total < 0:
        fl.infeasible("byte totals cannot be negative")
        fl.set(bytes_col, total)
        return
    if n <= 0:
        if total != 0:
            fl.infeasible(f"{'fwd' if fwd else 'bwd'} bytes without {'fwd' if fwd else 'bwd'} packets")
        fl.set(bytes_col, total)
        return
    fl.set(bytes_col, total)
    if n == 1:
        fl.set(min_col, total)
        fl.set(max_col, total)
        return
    mean = total / n
    if mean < fl.get(min_col):
        fl.set(min_col, floor(mean))
    if mean > fl.get(max_col):
        fl.set(max_col, np.ceil(mean))


def _set_dir_extreme(fl: _Flow, value: float, fwd: bool, which: str) -> None:
    """Set a direction's Min or Max packet length."""
    count_col, bytes_col, min_col, max_col, mean_col = (
        (F, LF, FMIN, FMAX, FMEAN) if fwd else (B, LB, BMIN, BMAX, BMEAN))
    value = float(round(value))
    n = fl.get(count_col)
    if n <= 0:
        if value != 0:
            fl.infeasible("packet length for a direction with no packets")
        fl.set(min_col if which == "min" else max_col, value)
        return
    if n == 1:
        _set_dir_bytes(fl, value, fwd)          # the single packet is min, max and total
        return
    mean = fl.get(bytes_col) / n
    if which == "max":
        if value < mean:
            fl.infeasible("max packet length below the direction's mean")
        fl.set(max_col, value)
        if fl.get(min_col) > value:
            fl.set(min_col, value)
    else:
        if value > mean:
            fl.infeasible("min packet length above the direction's mean")
        fl.set(min_col, value)
        if fl.get(max_col) < value:
            fl.set(max_col, value)


def _set_total_bytes(fl: _Flow, total: float) -> None:
    """Distribute a new flow byte total over fwd/bwd in the current proportion."""
    total = max(0.0, float(round(total)))
    lf, lb = fl.get(LF), fl.get(LB)
    share = lf / (lf + lb) if (lf + lb) > 0 else 1.0
    if fl.get(B) <= 0:
        share = 1.0
    new_lf = float(round(total * share))
    _set_dir_bytes(fl, new_lf, fwd=True)
    _set_dir_bytes(fl, total - new_lf, fwd=False)


def _set_duration_for_rate(fl: _Flow, rate: float, numerator: float) -> None:
    if rate <= 0 or numerator <= 0:
        fl.infeasible("rate cannot be reached by changing duration (zero numerator or rate)")
        return
    dur = round(numerator / rate * 1e6)
    if dur < 1:
        fl.infeasible("required duration below 1 microsecond")
        dur = 1
    fl.set(DUR, dur)


def _set_ordered(fl: _Flow, group, target: str, value: float) -> None:
    """Set one of (min, mean, max[, total]) and move neighbours only as needed to keep order."""
    mn, me, mx, tot = group
    count_col = F if group is FWD_IAT else B if group is BWD_IAT else None
    if count_col and fl.get(count_col) <= 1 and value != 0:
        fl.infeasible("IAT statistics must be 0 for a direction with at most one packet")
    fl.set(target, value)
    v = lambda c: fl.get(c)  # noqa: E731

    def up(col, floor_value):
        """Raise col to at least floor_value (rounding up for whole-number columns)."""
        need = np.ceil(floor_value) if col in INTEGER_COLUMNS else floor_value
        fl.set(col, max(v(col), need))

    def down(col, ceiling_value):
        """Lower col to at most ceiling_value (rounding down for whole-number columns)."""
        need = np.floor(ceiling_value) if col in INTEGER_COLUMNS else ceiling_value
        fl.set(col, min(v(col), need))

    if target == mn:
        up(me, v(mn)); up(mx, v(me))
        if tot: up(tot, v(mx))
    elif target == me:
        down(mn, v(me)); up(mx, v(me))
        if tot: up(tot, v(mx))
    elif target == mx:
        down(me, v(mx)); down(mn, v(me))
        if tot: up(tot, v(mx))
    elif tot and target == tot:
        down(mx, v(tot)); down(me, v(mx)); down(mn, v(me))


# ---------------------------------------------------------------------------
# Derived recomputation
# ---------------------------------------------------------------------------
def _recompute_derived(fl: _Flow, first_fwd_len: float, target: str) -> None:
    c = fl.changed
    n_f, n_b = fl.get(F), fl.get(B)
    n = n_f + n_b

    if c & {F, LF} and n_f > 0:
        fl.set(FMEAN, fl.get(LF) / n_f)
    if c & {B, LB}:
        fl.set(BMEAN, fl.get(LB) / n_b if n_b > 0 else 0.0)
    if c & {FMAX, BMAX}:
        fl.set(PMAX, max(fl.get(FMAX), fl.get(BMAX)))
    if c & {FMIN, BMIN, B}:
        fl.set(PMIN, min(fl.get(FMIN), fl.get(BMIN)) if n_b > 0 else fl.get(FMIN))

    if c & {F, B, LF, LB, FMIN, FMAX} and n > 0:
        # CICFlowMeter counts the first fwd packet twice in flow-wide length statistics
        x = min(max(first_fwd_len, fl.get(FMIN)), fl.get(FMAX))
        if n_f == 1:
            x = fl.get(LF)
        pmean = (fl.get(LF) + fl.get(LB) + x) / (n + 1)
        fl.set(PMEAN, pmean)
        fl.set(AVG_SIZE, fl.get(PMEAN) * (n + 1) / n)

    dur = fl.get(DUR)
    if c & {DUR, F, B, LF, LB} and dur > 0:
        sec = dur / 1e6
        for col, num in ((BYTES_S, fl.get(LF) + fl.get(LB)), (PKTS_S, n), (FPKTS_S, n_f), (BPKTS_S, n_b)):
            fl.set(col, num / sec)

    if c & {F, B} and n_f > 0:
        fl.set(DOWN_UP, floor(n_b / n_f))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def coupled_perturb(record: pd.Series, feature: str, value: float) -> CoupledPerturbation:
    """
    Sets `feature` to `value` and adjusts the rest of the flow to stay consistent.
    The returned record has the same index as `record`.
    """
    fl = _Flow(record)
    value = float(value)
    method = METHOD_INDEPENDENT

    n_tot = fl.get(F) + fl.get(B)
    first_fwd = round(fl.get(PMEAN) * (n_tot + 1) - fl.get(LF) - fl.get(LB)) if fl.has(PMEAN, F, B, LF, LB) else 0.0

    if feature == DUR:
        method = "set duration; recompute rates"
        fl.set(DUR, value)
        if value < 0:
            fl.infeasible("negative duration")
    elif feature in (BYTES_S, PKTS_S, FPKTS_S, BPKTS_S):
        method = "solve duration for rate; recompute other rates"
        numerator = {BYTES_S: fl.get(LF) + fl.get(LB), PKTS_S: n_tot,
                     FPKTS_S: fl.get(F), BPKTS_S: fl.get(B)}[feature]
        _set_duration_for_rate(fl, value, numerator)
    elif feature == F:
        method = "set fwd count, keep mean size; recompute dependents"
        _set_fwd_count(fl, value)
    elif feature == B:
        method = "set bwd count, keep mean size; recompute dependents"
        _set_bwd_count(fl, value)
    elif feature == DOWN_UP:
        method = "set bwd count = ratio * fwd count; recompute dependents"
        if value < 0:
            fl.infeasible("negative Down/Up Ratio")
        _set_bwd_count(fl, max(0.0, round(value)) * fl.get(F))
    elif feature in (LF, LB):
        method = "set byte total, keep count; widen min/max if needed"
        _set_dir_bytes(fl, value, fwd=feature == LF)
    elif feature in (FMEAN, BMEAN):
        method = "solve byte total for mean; widen min/max if needed"
        fwd = feature == FMEAN
        n_dir = fl.get(F if fwd else B)
        if n_dir <= 0:
            if value != 0:
                fl.infeasible("mean packet length for a direction with no packets")
        else:
            _set_dir_bytes(fl, value * n_dir, fwd=fwd)
    elif feature in (FMAX, FMIN, BMAX, BMIN):
        method = "set direction min/max; recompute flow-wide min/max"
        _set_dir_extreme(fl, value, fwd=feature in (FMAX, FMIN), which="max" if feature in (FMAX, BMAX) else "min")
    elif feature == PMAX:
        method = "set the direction holding the flow max; recompute"
        fwd = fl.get(FMAX) >= fl.get(BMAX) or fl.get(B) <= 0
        _set_dir_extreme(fl, value, fwd=fwd, which="max")
    elif feature == PMIN:
        method = "set the direction holding the flow min; recompute"
        fwd = fl.get(B) <= 0 or fl.get(FMIN) <= fl.get(BMIN)
        _set_dir_extreme(fl, value, fwd=fwd, which="min")
    elif feature in (PMEAN, AVG_SIZE) and n_tot > 0:
        method = "solve flow byte total for mean size; split fwd/bwd proportionally"
        pmean = value if feature == PMEAN else value * n_tot / (n_tot + 1)
        _set_total_bytes(fl, pmean * (n_tot + 1) - first_fwd)
    elif feature == PSTD:
        method = "set std; variance = std^2"
        if value < 0:
            fl.infeasible("negative standard deviation")
        fl.set(PSTD, value)
        fl.set(PVAR, value ** 2)
    elif feature == PVAR:
        method = "set variance; std = sqrt(variance)"
        if value < 0:
            fl.infeasible("negative variance")
        fl.set(PVAR, value)
        fl.set(PSTD, sqrt(max(value, 0.0)))
    elif feature in (FSTD, BSTD):
        method = "set direction std"
        if fl.get(F if feature == FSTD else B) <= 1 and value != 0:
            fl.infeasible("std must be 0 for a direction with at most one packet")
        fl.set(feature, value)
    elif feature == ACT_DATA:
        method = "set act_data_pkt_fwd"
        if value > fl.get(F) or value < 0:
            fl.infeasible("act_data_pkt_fwd outside [0, Total Fwd Packets]")
        fl.set(ACT_DATA, value)
    else:
        group = next((g for g in ORDERED_GROUPS if feature in g), None)
        if group is not None:
            method = "set timing statistic; keep min <= mean <= max (<= total)"
            _set_ordered(fl, group, feature, value)
        else:
            lo, hi = _DOMAIN_LIMITS.get(feature, (None, None))
            rounded = round(value) if feature in INTEGER_COLUMNS else value
            if (lo is not None and rounded < lo) or (hi is not None and rounded > hi):
                fl.infeasible(f"{feature} outside its domain [{lo}, {hi}]")
            fl.set(feature, value)

    if feature not in fl.v:
        raise KeyError(f"Feature '{feature}' not in record")
    # The target itself is always set to the requested value when that was not solved for
    if feature not in (BYTES_S, PKTS_S, FPKTS_S, BPKTS_S, PMEAN, AVG_SIZE, FMEAN, BMEAN, PMAX, PMIN, DOWN_UP):
        fl.set(feature, value)

    _recompute_derived(fl, first_fwd, target=feature)
    if not fl.feasible and fl.v[feature] != value:
        # Not reachable consistently: write the requested value anyway so the candidate differs
        # from the original; the dependency check will then reject it.
        fl.set(feature, value)

    out = pd.Series({k: fl.v[k] for k in record.index}, index=record.index, dtype=float)
    return CoupledPerturbation(
        record=out,
        target_feature=feature,
        requested_value=value,
        realized_value=float(out[feature]),
        method=method,
        changed_features=sorted(c for c in fl.changed if c != feature),
        feasible=fl.feasible,
        note="; ".join(fl.notes),
    )
