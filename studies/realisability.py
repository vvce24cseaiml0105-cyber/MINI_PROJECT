"""
Packet-level realisability of flow feature vectors (proposal P1).

A CICFlowMeter flow summarises sequences of packet lengths and inter-arrival times (IATs) by
count, mean, min, max and standard deviation. Such a summary is realisable only if some sequence
of n values in [min, max], attaining both, with the given mean has the given standard deviation.
For fixed n, mean, min and max the achievable sample standard deviation (ddof = 1, as in
CICFlowMeter's SummaryStatistics) lies in [s_lo, s_hi]:
    s_lo: min and max attained once, the remaining n - 2 values all equal to their mean;
    s_hi: the remaining values pushed to the bounds (all at min or max except at most one).
This is a continuous relaxation (packet lengths are integers), so passing is a necessary
condition, which is the right direction for flagging unrealisable flows.

Blocks checked
    fwd_len   n = Total Fwd Packets,  Fwd Packet Length Mean/Min/Max/Std
    bwd_len   n = Total Backward Packets (if > 0),  Bwd Packet Length ...
    flow_len  n = N + 1 (CICFlowMeter counts the first fwd packet twice, rule S15),
              Packet Length Mean/Min/Max/Std
    fwd_iat   n = Total Fwd Packets - 1 (if >= 2),  Fwd IAT Mean/Min/Max/Std
    bwd_iat   n = Total Backward Packets - 1 (if >= 2),  Bwd IAT ...
    flow_iat  n = N - 1 (if >= 2),  Flow IAT Mean/Min/Max/Std

Checks are differential, as for the dependency rules: a perturbed flow is flagged only for blocks
that were feasible on the original flow and are infeasible after the perturbation.

repair(): projects each infeasible standard deviation onto [s_lo, s_hi] (and keeps
Packet Length Variance == Std ** 2), which makes the flow realisable at this level.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

F, B = "Total Fwd Packets", "Total Backward Packets"
BLOCKS: Dict[str, Tuple] = {
    # name: (count expression, mean, min, max, std)
    "fwd_len": (lambda d: d[F], "Fwd Packet Length Mean", "Fwd Packet Length Min", "Fwd Packet Length Max", "Fwd Packet Length Std"),
    "bwd_len": (lambda d: d[B], "Bwd Packet Length Mean", "Bwd Packet Length Min", "Bwd Packet Length Max", "Bwd Packet Length Std"),
    "flow_len": (lambda d: d[F] + d[B] + 1, "Packet Length Mean", "Min Packet Length", "Max Packet Length", "Packet Length Std"),
    "fwd_iat": (lambda d: d[F] - 1, "Fwd IAT Mean", "Fwd IAT Min", "Fwd IAT Max", "Fwd IAT Std"),
    "bwd_iat": (lambda d: d[B] - 1, "Bwd IAT Mean", "Bwd IAT Min", "Bwd IAT Max", "Bwd IAT Std"),
    "flow_iat": (lambda d: d[F] + d[B] - 1, "Flow IAT Mean", "Flow IAT Min", "Flow IAT Max", "Flow IAT Std"),
}
RTOL, ATOL = 5e-3, 1e-3        # float32 storage and ~3 significant figures for values >= 1e7


def std_bounds(n, mean, lo, hi) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised [s_lo, s_hi] of the sample std of n values in [lo, hi] attaining both, with the
    given mean. Returns (s_lo, s_hi, valid) where valid is False when no such sequence exists."""
    n, mean, lo, hi = (np.asarray(a, dtype=float) for a in (n, mean, lo, hi))
    span = np.maximum(hi - lo, 0.0)
    tol = ATOL + RTOL * np.maximum(np.abs(hi), np.abs(lo))
    valid = (n >= 1) & (lo <= mean + tol) & (mean <= hi + tol) & (lo <= hi + tol)
    one = n < 2
    valid &= ~one | (span <= tol)                       # a single value: min == max
    m = np.maximum(n - 2, 0)
    S = mean * n
    rem = S - lo - hi                                   # sum of the n - 2 inner values
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(m > 0, rem / np.where(m > 0, m, 1), 0.0)
        valid &= (m == 0) | ((r >= lo - tol) & (r <= hi + tol))
        valid &= (m > 0) | (np.abs(rem) <= tol * np.maximum(n, 1)) | one
        ss_min = lo ** 2 + hi ** 2 + m * r ** 2
        q = np.clip(np.where(span > 0, (rem - m * lo) / np.where(span > 0, span, 1), 0.0), 0, m)
        k = np.floor(q)
        frac = lo + (q - k) * span
        ss_max = lo ** 2 + hi ** 2 + k * hi ** 2 + np.where(m - k >= 1, frac ** 2 + (m - k - 1) * lo ** 2, 0.0)
        denom = np.where(n >= 2, n - 1, 1)
        v_lo = np.maximum((ss_min - n * mean ** 2) / denom, 0.0)
        v_hi = np.maximum((ss_max - n * mean ** 2) / denom, 0.0)
    s_lo, s_hi = np.sqrt(v_lo), np.sqrt(v_hi)
    s_lo = np.where(one, 0.0, s_lo)
    s_hi = np.where(one, 0.0, s_hi)
    return s_lo, s_hi, valid


def block_status(flows: pd.DataFrame) -> pd.DataFrame:
    """True where a block is realisable (or not applicable); one column per block."""
    out = {}
    for name, (count, mean, lo, hi, std) in BLOCKS.items():
        n = np.asarray(count(flows), dtype=float)
        applicable = n >= 1
        s_lo, s_hi, valid = std_bounds(n, flows[mean], flows[lo], flows[hi])
        s = flows[std].to_numpy(dtype=float)
        tol = ATOL + RTOL * np.maximum(s_hi, np.abs(s))
        ok = valid & (s >= s_lo - tol) & (s <= s_hi + tol)
        out[name] = ok | ~applicable
    return pd.DataFrame(out, index=flows.index)


def introduced(original: pd.DataFrame, perturbed: pd.DataFrame) -> pd.DataFrame:
    """Blocks realisable on the original row but not on the perturbed row (rows aligned)."""
    a = block_status(original.reset_index(drop=True))
    b = block_status(perturbed.reset_index(drop=True))
    return a & ~b


def _repair_bounds(out: pd.DataFrame, block: str, integer: bool) -> None:
    """Move min/max (in place) so that n values in [min, max], attaining both, can have the mean:
    n == 1 -> min = max = mean; n == 2 -> centre the span on the mean (min >= 0);
    n > 2  -> if the inner values' mean falls below min, lower min (not below 0), then lower max;
              if it rises above max, raise max."""
    count, mean, lo, hi, _ = BLOCKS[block]
    n = np.asarray(count(out), dtype=float)
    mu, a, b = (out[c].to_numpy(dtype=float).copy() for c in (mean, lo, hi))
    S = mu * n
    one, two, many = n == 1, n == 2, n > 2
    a[one], b[one] = mu[one], mu[one]
    half = np.maximum(b - a, 0) / 2
    a2 = np.maximum(mu - half, 0.0)
    a[two], b[two] = a2[two], (2 * mu - a2)[two]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (S - a - b) / np.maximum(n - 2, 1)
        low = many & (r < a)
        a[low] = np.maximum((S - b)[low] / (n[low] - 1), 0.0)          # inner values all at the new min
        r = (S - a - b) / np.maximum(n - 2, 1)
        still = many & (r < a)
        b[still] = (S - (n - 1) * a)[still]                             # min fixed at 0: lower max
        high = many & (r > b)
        b[high] = (S - a)[high] / (n[high] - 1)
    if integer:
        a, b = np.floor(a + 1e-9), np.ceil(b - 1e-9)
    out[lo], out[hi] = a, b


def repair(flows: pd.DataFrame, bounds: bool = True) -> pd.DataFrame:
    """Make every statistic block realisable where possible: optionally move min/max (bounds=True),
    then clip each standard deviation into its achievable range. Flow-wide Min/Max Packet Length are
    recomputed from the two directions (rules S7/S8); Packet Length Variance follows its Std."""
    out = flows.copy()
    if bounds:
        _repair_bounds(out, "fwd_len", integer=True)
        has_b = out[B] > 0
        tmp = out.copy()
        _repair_bounds(tmp, "bwd_len", integer=True)
        for c in ("Bwd Packet Length Min", "Bwd Packet Length Max"):
            out.loc[has_b, c] = tmp.loc[has_b, c]
        out["Max Packet Length"] = np.where(has_b, np.maximum(out["Fwd Packet Length Max"], out["Bwd Packet Length Max"]),
                                            out["Fwd Packet Length Max"])
        out["Min Packet Length"] = np.where(has_b, np.minimum(out["Fwd Packet Length Min"], out["Bwd Packet Length Min"]),
                                            out["Fwd Packet Length Min"])
        for blk in ("fwd_iat", "bwd_iat", "flow_iat"):
            n = np.asarray(BLOCKS[blk][0](out), dtype=float)
            tmp = out.copy()
            _repair_bounds(tmp, blk, integer=False)
            for c in BLOCKS[blk][2:4]:
                out[c] = np.where(n >= 1, tmp[c], out[c])
    for name, (count, mean, lo, hi, std) in BLOCKS.items():
        n = np.asarray(count(out), dtype=float)
        s_lo, s_hi, valid = std_bounds(n, out[mean], out[lo], out[hi])
        fix = valid & (n >= 1)
        s = out[std].to_numpy(dtype=float)
        out[std] = np.where(fix, np.clip(s, s_lo, s_hi), s)
    if "Packet Length Variance" in out:
        out["Packet Length Variance"] = out["Packet Length Std"] ** 2
    return out
