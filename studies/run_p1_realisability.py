"""
Proposal P1: packet-level realisability of perturbed flows, and the dependency effect on
realisable flows only.

For one pipeline seed: same split, records and candidates as P2 (single XGBoost detector).
Three perturbation modes on identical candidate values:
    single            target feature only
    coupled           dependency-consistent (31 rules), standard deviations left unchanged
    coupled_repaired  coupled, then every standard deviation projected into its achievable range
                      (studies.realisability.repair); must still pass the 31 rules
For each candidate: which statistic blocks it makes unrealisable (differential), label kept,
and SHAP similarity to the original explanation.

    python -m studies.run_p1_realisability --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed 42 \
        --out reports/studies/p1_realisability/tuesday/seed_42
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_model_instability import _Names, generate_candidates  # noqa: E402
from src.batch_experiment import DEFAULT_FEATURES, select_records  # noqa: E402
from src.experiment_data import SPLIT_RANDOM, SPLIT_TEMPORAL, prepare_split  # noqa: E402
from src.gap_analysis import cluster_mean_ci  # noqa: E402
from src.model_instability import build_family  # noqa: E402
from src.network_constraints import STATUS_FAIL, evaluate_rules  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.robustness_metrics import compare_explanations  # noqa: E402
from studies.guard import guarded_out  # noqa: E402
from studies.realisability import BLOCKS, introduced, repair  # noqa: E402

METRICS = ("ers", "cosine", "top5_overlap")


def _log(t0, msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def summarise(df, n_boot, seed):
    rates, effects = [], []
    for mode, g in df.groupby("mode", sort=False):
        r = cluster_mean_ci(g["realisable"].astype(float), g["record_pos"], n_boot, seed)
        rates.append({"mode": mode, "feature": "all", **r})
        for f, gf in g.groupby("feature", sort=False):
            rates.append({"mode": mode, "feature": f, "mean": float(gf["realisable"].mean()), "n": len(gf)})
    subsets = {"all label-kept": df["label_kept"],
               "realisable only": df["label_kept"] & df["realisable"]}
    for sname, mask in subsets.items():
        d = df[mask]
        for m in METRICS:
            cells = d.groupby(["mode", "record_pos", "feature"])[m].mean().unstack("mode")
            for a, b in (("coupled", "single"), ("coupled_repaired", "single"), ("coupled_repaired", "coupled")):
                if a in cells and b in cells:
                    w = (cells[a] - cells[b]).dropna().reset_index()
                    effects.append({"subset": sname, "contrast": f"{a} - {b}", "metric": m, "n_cells": len(w),
                                    **cluster_mean_ci(w[0], w["record_pos"], n_boot, seed)})
            for mode in cells.columns:
                c = cells[mode].dropna().reset_index()
                effects.append({"subset": sname, "contrast": f"level {mode}", "metric": m, "n_cells": len(c),
                                **cluster_mean_ci(c[mode], c["record_pos"], n_boot, seed)})
    return pd.DataFrame(rates), pd.DataFrame(effects)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--attack-cap", type=int, default=None)
    ap.add_argument("--records-per-class", type=int, default=50)
    ap.add_argument("--n-candidates", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--study", choices=["p1_realisability", "p6_transfer"], default="p1_realisability",
                    help="p6_transfer: the same measurements on capture days not used before (proposal P6)")
    args = ap.parse_args()
    out = guarded_out(args.out, args.study)
    t0 = time.time()

    split, _, sampling = prepare_split(args.csv, random_seed=args.seed, split=args.split,
                                       gap_fraction=args.gap, attack_cap=args.attack_cap)
    X_tr, y_tr, X_test = split["X_train"], split["y_train"], split["X_test"]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=args.seed)
    names = list(X_tr.columns)
    model = build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed)
    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    chosen = select_records(split["y_raw_test"], args.records_per_class, args.seed, model.predict(X_test) == y_true)
    exp = PerturbationExperiment(_Names(names), None, X_fit)
    P, M = generate_candidates(exp, X_test, chosen, DEFAULT_FEATURES, args.n_candidates, args.seed)

    # repaired copies of the coupled candidates; they must still pass the 31 rules (differential)
    cmask = (M["mode"] == "coupled").to_numpy()
    R = repair(P[cmask].reset_index(drop=True))
    MR = M[cmask].reset_index(drop=True).assign(mode="coupled_repaired")
    orig_R = X_test.iloc[MR["record_pos"].to_numpy()][names].astype(float).reset_index(drop=True)
    pre = (evaluate_rules(orig_R) == STATUS_FAIL).to_numpy()
    rule_ok = ~((evaluate_rules(R) == STATUS_FAIL).to_numpy() & ~pre).any(axis=1)
    R, MR = R[rule_ok].reset_index(drop=True), MR[rule_ok].reset_index(drop=True)
    P, M = pd.concat([P, R], ignore_index=True), pd.concat([M, MR], ignore_index=True)
    _log(t0, f"{len(P)} perturbed flows; repaired coupled kept by the rules: {rule_ok.mean():.1%}")

    orig = X_test.iloc[M["record_pos"].to_numpy()][names].astype(float).reset_index(drop=True)
    intro = introduced(orig, P)
    M["realisable"] = ~intro.any(axis=1).to_numpy()
    for b in BLOCKS:
        M[f"breaks_{b}"] = intro[b].to_numpy()
    X0 = X_test.iloc[chosen["record_pos"].to_numpy()][names].astype(float)
    pos = {p: i for i, p in enumerate(chosen["record_pos"])}
    ri = M["record_pos"].map(pos).to_numpy()
    phi0, y0 = model.shap(X0), model.predict(X0)
    phiP, yP = model.shap(P), model.predict(P)
    M["label_kept"] = yP == y0[ri]
    cmp = [compare_explanations(a, b) for a, b in zip(phi0[ri], phiP)]
    for m in METRICS:
        M[m] = pd.to_numeric(pd.Series([c[m] for c in cmp]), errors="coerce")
    M.to_parquet(out / "candidates.parquet", index=False)
    rates, effects = summarise(M, args.n_boot, args.seed)
    rates.to_csv(out / "realisability_rates.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)
    blocks = M.groupby("mode")[[f"breaks_{b}" for b in BLOCKS]].mean()
    blocks.to_csv(out / "blocks_broken.csv")
    meta = {"source_csv": args.csv, "sampling": sampling, "seed": args.seed, "split": args.split,
            "n_records": int(len(chosen)), "n_candidates": M["mode"].value_counts().to_dict(),
            "repaired_rule_pass_rate": float(rule_ok.mean()),
            "realisable_rate": M.groupby("mode")["realisable"].mean().to_dict(),
            "runtime_seconds": round(time.time() - t0, 1)}
    (out / "study_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(t0, f"realisable: {meta['realisable_rate']}; done -> {out}")


if __name__ == "__main__":
    main()
