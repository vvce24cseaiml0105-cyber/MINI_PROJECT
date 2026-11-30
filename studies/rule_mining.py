"""
Rule transfer and automatic rule mining (proposal P6).

transfer_table()  violation rate of every hand-written dependency rule (src/network_constraints) on
                  each CICIDS2017 capture day, including days never used when the rules were chosen.
mine_rules()      data-driven candidate rules from one day:
                    order      a <= b                      (pairs of features)
                    product    a * b == c   (relative tol)  (a, b, c from the count/size/time/rate set)
                  a candidate is kept if it holds in >= `support` of flows where it is non-trivial
                  (not all three values zero) and is non-trivial in >= `min_active` of flows.
evaluate_mined()  violation rates of mined rules on other days (transfer of data-mined rules).
"""

from itertools import combinations_with_replacement, permutations
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from src.network_constraints import RULES, STATUS_FAIL, STATUS_NA, evaluate_rules

PRODUCT_FEATURES = (
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Flow Bytes/s",
    "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s", "Packet Length Mean", "Average Packet Size",
    "Fwd IAT Total", "Fwd IAT Mean", "Bwd IAT Total", "Bwd IAT Mean", "Flow IAT Mean",
    "Packet Length Std", "Packet Length Variance", "act_data_pkt_fwd",
)


def transfer_table(days: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for day, X in days.items():
        st = evaluate_rules(X)
        for r in RULES:
            s = st[r.rule_id]
            applicable = (s != STATUS_NA).sum()
            rows.append({"day": day, "rule": r.rule_id, "group": r.group, "n_flows": len(X),
                         "applicable": int(applicable), "violations": int((s == STATUS_FAIL).sum()),
                         "violation_rate": float((s == STATUS_FAIL).sum() / max(applicable, 1))})
    return pd.DataFrame(rows)


def _rel_close(a, b, rtol=6e-3, atol=1e-6):
    return np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))


def mine_rules(X: pd.DataFrame, support: float = 0.9995, min_active: float = 0.05,
               product_features: Sequence[str] = PRODUCT_FEATURES) -> pd.DataFrame:
    cols = [c for c in X.columns if X[c].std() > 0]
    V = {c: X[c].to_numpy(dtype=float) for c in cols}
    rows: List[Dict] = []
    for a, b in permutations(cols, 2):
        x, y = V[a], V[b]
        active = (x != 0) | (y != 0)
        if active.mean() < min_active:
            continue
        hold = (x[active] <= y[active] + 1e-6 + 1e-4 * np.abs(y[active])).mean()
        if hold >= support and (x[active] < y[active]).mean() > 0.01:      # skip near-identities
            rows.append({"kind": "order", "lhs": a, "rhs": b, "support": float(hold), "active": float(active.mean())})
    pf = [c for c in product_features if c in V]
    for a, b in combinations_with_replacement(pf, 2):
        p = V[a] * V[b]
        for c in pf:
            if c in (a, b):
                continue
            z = V[c]
            active = (p != 0) | (z != 0)
            if active.mean() < min_active:
                continue
            hold = _rel_close(p[active], z[active]).mean()
            if hold >= support:
                rows.append({"kind": "product", "lhs": f"{a} * {b}", "rhs": c, "support": float(hold),
                             "active": float(active.mean())})
    return pd.DataFrame(rows)


def evaluate_mined(rules: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in rules.itertuples():
        if r.kind == "order":
            if r.lhs not in X or r.rhs not in X:
                continue
            x, y = X[r.lhs].to_numpy(float), X[r.rhs].to_numpy(float)
            active = (x != 0) | (y != 0)
            ok = x[active] <= y[active] + 1e-6 + 1e-4 * np.abs(y[active])
        else:
            a, b = r.lhs.split(" * ")
            p, z = X[a].to_numpy(float) * X[b].to_numpy(float), X[r.rhs].to_numpy(float)
            active = (p != 0) | (z != 0)
            ok = _rel_close(p[active], z[active])
        out.append({"kind": r.kind, "lhs": r.lhs, "rhs": r.rhs,
                    "violation_rate": float(1 - ok.mean()) if active.any() else np.nan, "active": int(active.sum())})
    return pd.DataFrame(out)


def rediscovered(mined: pd.DataFrame) -> Dict[str, bool]:
    """Which hand-written identities are recovered as mined product/order rules."""
    m = set(zip(mined["kind"], mined["lhs"], mined["rhs"])) if len(mined) else set()
    has = lambda k, l, r: (k, l, r) in m  # noqa: E731
    prod = lambda a, b, c: has("product", f"{a} * {b}", c) or has("product", f"{b} * {a}", c)  # noqa: E731
    return {
        "S4 fwd mean * fwd packets == fwd bytes": prod("Fwd Packet Length Mean", "Total Fwd Packets", "Total Length of Fwd Packets"),
        "S5 bwd mean * bwd packets == bwd bytes": prod("Bwd Packet Length Mean", "Total Backward Packets", "Total Length of Bwd Packets"),
        "S10 std * std == variance": prod("Packet Length Std", "Packet Length Std", "Packet Length Variance"),
        "S1 fwd min <= fwd mean": has("order", "Fwd Packet Length Min", "Fwd Packet Length Mean"),
        "S1 fwd mean <= fwd max": has("order", "Fwd Packet Length Mean", "Fwd Packet Length Max"),
        "T2 flow IAT min <= mean": has("order", "Flow IAT Min", "Flow IAT Mean"),
        "T2 flow IAT mean <= max": has("order", "Flow IAT Mean", "Flow IAT Max"),
        "C3 act_data_pkt_fwd <= fwd packets": has("order", "act_data_pkt_fwd", "Total Fwd Packets"),
    }
