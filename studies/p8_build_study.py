"""
Proposal P8: build the trial set for an analyst study (does explanation drift change decisions?).

For each sampled test flow (correctly classified by a single XGBoost detector) the trial holds:
  - the flow's key features and the detector's decision (unchanged in every condition),
  - the true explanation (exact TreeSHAP, top 8 features),
  - a manipulated explanation: the explanation of a dependency-consistent, label- and
    confidence-preserving variant found by the explanation-directed search (studies.attack_engine,
    greedy, 192 queries, |dlog-odds| <= 0.5), shown as if it explained the same alert,
  - the ground-truth label.
Conditions shown by the app: none / true / manipulated (assigned per trial, per participant).

    python -m studies.p8_build_study --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --n-trials 24 \
        --out reports/studies/p8_analyst/trials_tuesday.json

Running a study with people requires ethics approval and informed consent; this script only builds
the materials.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.batch_experiment import select_records  # noqa: E402
from src.config import FEATURE_CONSTRAINTS  # noqa: E402
from src.experiment_data import prepare_split  # noqa: E402
from src.model_instability import build_family  # noqa: E402
from studies.attack_engine import AttackEngine, AttackSpec  # noqa: E402
from studies.guard import ROOT, STUDY_REPORTS, ProtectedPathError  # noqa: E402

SHOW_FEATURES = ("Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                 "Total Length of Fwd Packets", "Flow Bytes/s", "Init_Win_bytes_forward")


def top(names, phi, k=8):
    order = np.argsort(-np.abs(phi))[:k]
    return [{"feature": names[i], "contribution": round(float(phi[i]), 4)} for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-trials", type=int, default=24)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = (ROOT / args.out).resolve()
    base = (STUDY_REPORTS / "p8_analyst").resolve()
    if base not in out.parents:
        raise ProtectedPathError(f"--out must be inside {base}")
    out.parent.mkdir(parents=True, exist_ok=True)

    split, _, _ = prepare_split(args.csv, random_seed=args.seed)
    X_tr, y_tr, X_test = split["X_train"], split["y_train"], split["X_test"]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=args.seed)
    names = list(X_tr.columns)
    model = build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed)
    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    n_cls = pd.Series(split["y_raw_test"]).nunique()
    chosen = select_records(split["y_raw_test"], int(np.ceil(args.n_trials / n_cls)), args.seed,
                            model.predict(X_test) == y_true).head(args.n_trials)
    eng = AttackEngine(model, X_fit, FEATURE_CONSTRAINTS, names)
    trials = []
    for t, rec in enumerate(chosen.itertuples()):
        x0 = X_test.iloc[rec.record_pos][names].astype(float)
        r = eng.run(x0, AttackSpec("greedy", 192, "coupled", 0.5, seed=args.seed * 1000 + t))
        m0 = float(model.score(pd.DataFrame([x0]))[0])
        trials.append({
            "trial_id": f"T{t:03d}", "true_label": str(rec.true_class),
            "decision": "attack" if m0 > 0 else "benign", "log_odds": round(m0, 3),
            "flow": {f: float(x0[f]) for f in SHOW_FEATURES if f in x0},
            "explanation_true": top(names, r["_phi0"]),
            "explanation_manipulated": top(names, r["_phi"]),
            "manipulation_ers": r["ers"], "manipulation_top5_overlap": r["top5_overlap"],
        })
    out.write_text(json.dumps({"source_csv": args.csv, "seed": args.seed, "trials": trials}, indent=1), encoding="utf-8")
    print(f"wrote {len(trials)} trials to {out}")


if __name__ == "__main__":
    main()
