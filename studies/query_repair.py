"""
Projection of arbitrary flow vectors onto CICFlowMeter-consistent flows (proposal P5).

Model-agnostic explainers (LIME, KernelSHAP) query the detector on synthetic points that mix
features of different flows. Most of these points break the dependency rules. project_valid()
treats the root quantities of each row as given (packet counts, byte totals, per-direction
min/max lengths, duration, timing groups) and recomputes everything derived from them with the
conventions of src/network_constraints.py:
    counts: integers, fwd >= 1, bwd >= 0; byte totals and lengths: whole bytes >= 0
    per-direction min <= mean <= max (mean = bytes / packets; bounds widened if needed),
    zero bwd statistics when there are no bwd packets
    flow-wide Min/Max Packet Length from the two directions; Packet Length Mean with the
    double-counted first fwd packet (taken as the fwd minimum); Average Packet Size; rates;
    Down/Up Ratio
    timing groups ordered (min <= mean <= max <= total), zero for directions with <= 1 packet
    standard deviations made realisable (studies.realisability.repair); Variance = Std ** 2
It is used as a query filter: predict(project_valid(Z)) instead of predict(Z), after
El-Mahmoud et al. (2026), who repair explainer queries in encoded space.
"""

import numpy as np
import pandas as pd

from src.network_constraints import (AVG_SIZE, B, BMAX, BMEAN, BMIN, BPKTS_S, BSTD, BYTES_S, DOWN_UP, DUR, F,
                                     FMAX, FMEAN, FMIN, FPKTS_S, LB, LF, PKTS_S, PMAX, PMEAN, PMIN)
from studies.realisability import BLOCKS, _repair_bounds, repair


TIMING = [("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max", None),
          ("Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max", "Fwd IAT Total"),
          ("Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max", "Bwd IAT Total"),
          ("Active Min", "Active Mean", "Active Max", None),
          ("Idle Min", "Idle Mean", "Idle Max", None)]


def project_valid(Z: pd.DataFrame) -> pd.DataFrame:
    d = Z.copy().astype(float)
    cols = set(d.columns)
    d[F] = np.maximum(np.round(d[F]), 1)
    d[B] = np.maximum(np.round(d[B]), 0)
    for c in (LF, LB, FMIN, FMAX, BMIN, BMAX):
        d[c] = np.maximum(np.round(d[c]), 0)
    d[DUR] = np.maximum(np.round(d[DUR]), 0)
    # domains of features that no derivation ties to others (rules P1, S12, W1)
    if "Destination Port" in cols:
        d["Destination Port"] = np.clip(np.round(d["Destination Port"]), 0, 65535)
    for c in ("Fwd Header Length", "Bwd Header Length"):
        if c in cols:
            d[c] = np.maximum(np.round(d[c]), 0)
    for c in ("Init_Win_bytes_forward", "Init_Win_bytes_backward"):
        if c in cols:
            d[c] = np.maximum(np.round(d[c]), -1)
    # fwd direction
    d[FMIN], d[FMAX] = np.minimum(d[FMIN], d[FMAX]), np.maximum(d[FMIN], d[FMAX])
    d[FMEAN] = d[LF] / d[F]
    d[FMIN] = np.minimum(d[FMIN], np.floor(d[FMEAN]))
    d[FMAX] = np.maximum(d[FMAX], np.ceil(d[FMEAN]))
    one_f = d[F] == 1
    d.loc[one_f, [FMIN, FMAX]] = np.c_[d.loc[one_f, LF], d.loc[one_f, LF]]
    # bwd direction
    no_b = d[B] == 0
    d[BMIN], d[BMAX] = np.minimum(d[BMIN], d[BMAX]), np.maximum(d[BMIN], d[BMAX])
    d[BMEAN] = np.where(no_b, 0.0, d[LB] / np.maximum(d[B], 1))
    d[BMIN] = np.minimum(d[BMIN], np.floor(d[BMEAN]))
    d[BMAX] = np.maximum(d[BMAX], np.ceil(d[BMEAN]))
    one_b = d[B] == 1
    d.loc[one_b, [BMIN, BMAX]] = np.c_[d.loc[one_b, LB], d.loc[one_b, LB]]
    d.loc[no_b, [LB, BMIN, BMAX, BMEAN, BSTD]] = 0.0
    if "act_data_pkt_fwd" in cols:
        d["act_data_pkt_fwd"] = np.clip(np.round(d["act_data_pkt_fwd"]), 0, d[F])
    # make each direction's length and timing blocks realisable before flow-wide values are derived
    _repair_bounds(d, "fwd_len", integer=True)
    tmp = d.copy()
    _repair_bounds(tmp, "bwd_len", integer=True)
    has_b = d[B] > 0
    for c in (BMIN, BMAX):
        d.loc[has_b, c] = tmp.loc[has_b, c]
    # flow-wide length statistics; keep Packet Length Mean when its implied first fwd packet is valid
    d[PMAX] = np.where(no_b, d[FMAX], np.maximum(d[FMAX], d[BMAX]))
    d[PMIN] = np.where(no_b, d[FMIN], np.minimum(d[FMIN], d[BMIN]))
    n = d[F] + d[B]
    implied = d[PMEAN] * (n + 1) - d[LF] - d[LB]
    ok = (np.abs(implied - np.round(implied)) <= 1e-3 * np.maximum(1, np.abs(implied))) &          (implied >= d[FMIN] - 1e-6) & (implied <= d[FMAX] + 1e-6)
    first = np.where(one_f, d[LF], np.clip(np.round(implied), d[FMIN], d[FMAX]))
    d[PMEAN] = np.where(ok & ~one_f, d[PMEAN], (d[LF] + d[LB] + first) / (n + 1))
    if AVG_SIZE in cols:
        d[AVG_SIZE] = d[PMEAN] * (n + 1) / n
    sec = np.where(d[DUR] > 0, d[DUR] / 1e6, np.nan)
    for c, num in ((BYTES_S, d[LF] + d[LB]), (PKTS_S, n), (FPKTS_S, d[F]), (BPKTS_S, d[B])):
        if c in cols:
            expected = num / sec
            off = np.abs(d[c] - expected) > 6e-3 * np.maximum(np.abs(expected), 1e-6)
            d[c] = np.where((d[DUR] > 0) & off, expected, d[c])
    if DOWN_UP in cols:
        d[DOWN_UP] = np.floor(d[B] / d[F])
    # timing groups
    for lo, mid, hi, tot in TIMING:
        if not {lo, mid, hi} <= cols:
            continue
        v = np.sort(np.maximum(d[[lo, mid, hi]].to_numpy(), 0), axis=1)
        d[lo], d[mid], d[hi] = v[:, 0], v[:, 1], v[:, 2]
        if tot and tot in cols:
            d[tot] = np.maximum(d[tot], d[hi])
    for grp, cnt in ((TIMING[1], F), (TIMING[2], B)):
        few = d[cnt] <= 1
        d.loc[few, [c for c in grp if c] + [grp[0].replace("Min", "Std")]] = 0.0
    for blk in ("fwd_iat", "bwd_iat", "flow_iat"):
        nb = np.asarray(BLOCKS[blk][0](d), dtype=float)
        tmp = d.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            _repair_bounds(tmp, blk, integer=False)
        for c in BLOCKS[blk][2:4]:
            d[c] = np.where(nb >= 1, tmp[c], d[c])
    for lo, mid, hi, tot in TIMING[1:3]:
        if tot in cols:
            d[tot] = np.maximum(d[tot], d[hi])
    for c in ("Fwd IAT Total", "Flow IAT Max"):
        if c in cols:
            d[c] = np.round(d[c])
    with np.errstate(divide="ignore", invalid="ignore"):
        return repair(d, bounds=False)
