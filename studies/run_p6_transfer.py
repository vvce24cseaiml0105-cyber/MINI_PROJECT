"""
Proposal P6, parts A and B: do the dependency rules (and data-mined rules) transfer across days?

    python -m studies.run_p6_transfer --out reports/studies/p6_transfer/rules

A  violation rate of each of the 31 hand-written rules on all eight CICIDS2017 capture days
   (a sample of up to --sample flows per day; days not used when the rules were chosen are marked)
B  rules mined automatically from one day (--mine-day), which hand-written identities they
   rediscover, and their violation rates on the other days

Part C (the dependency effect on the new days) uses studies.run_p1_realisability --study p6_transfer.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_dataset  # noqa: E402
from src.validation import normalize_column_name  # noqa: E402
from studies.guard import guarded_out  # noqa: E402
from studies.rule_mining import evaluate_mined, mine_rules, rediscovered, transfer_table  # noqa: E402

DAYS = {
    "Monday (benign)": "D:/Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday": "D:/Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday": "D:/Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday web attacks": "D:/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday infiltration": "D:/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday morning (bot)": "D:/Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday PortScan": "D:/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday DDoS": "D:/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
USED_FOR_RULE_DESIGN = {"Tuesday", "Wednesday", "Thursday web attacks", "Friday DDoS"}


def load_day(path: str, sample: int, seed: int) -> pd.DataFrame:
    df, _ = load_dataset(path, filename=Path(path).name, sample_size=sample, random_seed=seed)
    df.columns = [normalize_column_name(c) for c in df.columns]
    num = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    return num.dropna().drop_duplicates().reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=100_000)
    ap.add_argument("--mine-day", default="Tuesday")
    ap.add_argument("--mine-sample", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = guarded_out(args.out, "p6_transfer")
    t0 = time.time()
    tables, mined_eval, sizes = [], [], {}
    mined = None
    # mine first (on its own sample) so every other day can be evaluated as it is loaded
    M = load_day(DAYS[args.mine_day], args.mine_sample, args.seed)
    mined = mine_rules(M)
    mined.to_csv(out / "mined_rules.csv", index=False)
    redis = rediscovered(mined)
    print(f"[{time.time() - t0:5.0f}s] mined {len(mined)} rules on {args.mine_day}", flush=True)
    del M
    for day, path in DAYS.items():
        X = load_day(path, args.sample, args.seed)
        sizes[day] = len(X)
        t = transfer_table({day: X})
        t["used_for_rule_design"] = day in USED_FOR_RULE_DESIGN
        tables.append(t)
        e = evaluate_mined(mined, X).assign(day=day)
        mined_eval.append(e)
        print(f"[{time.time() - t0:5.0f}s] {day}: {len(X)} flows; hand rules max violation "
              f"{t['violation_rate'].max():.4%}; mined rules violated >0.1%: {(e['violation_rate'] > 1e-3).sum()}",
              flush=True)
        del X
    T = pd.concat(tables, ignore_index=True)
    T.to_csv(out / "rule_transfer.csv", index=False)
    E = pd.concat(mined_eval, ignore_index=True)
    E.to_csv(out / "mined_rule_transfer.csv", index=False)
    meta = {"days": DAYS, "flows_per_day": sizes, "sample": args.sample, "mine_day": args.mine_day,
            "n_mined": int(len(mined)), "mined_by_kind": mined["kind"].value_counts().to_dict() if len(mined) else {},
            "rediscovered_hand_rules": redis, "runtime_seconds": round(time.time() - t0, 1)}
    (out / "study_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
