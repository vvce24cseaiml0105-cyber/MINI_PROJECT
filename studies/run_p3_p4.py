"""
Proposals P4 (stronger, query-matched explanation attacks) and P3 (explanation defences).

    python -m studies.run_p3_p4 --part p4 --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed 42 \
        --out reports/studies/p3_p4/tuesday/seed_42
    python -m studies.run_p3_p4 --part p3 ... (same arguments)

Common setup (as P2): split; 20 % of the training partition held out (used only for monitor
reference data); detectors fitted on the remaining 80 %. Records are test flows correctly
classified by every detector used in the part. All attacks use dependency-consistent (coupled)
edits of the nine client-controllable features.

Part p4  (target: single XGBoost)
    grid      4 policies x budgets {48, 96, 192, 384} x {label kept, + |dlog-odds| <= 0.5}
    transfer  greedy (192) crafted on a surrogate (XGBoost with another seed; Random Forest),
              evaluated on the target
    fairwash  biased-background attack on interventional TreeSHAP (global importance)
Part p3  (detectors: single XGBoost, seed-averaged XGBoost, coupled-augmentation XGBoost)
    attacks   random, greedy, evolutionary (192) x {label kept, + |dlog-odds| <= 0.5}
    monitors  explanation-kNN and input-kNN scores of every final flow and of 1,000 clean flows
    adaptive  greedy (192, label kept) that must stay below the explanation monitor's 5 % FPR
              threshold; and, for single XGBoost, greedy on the group-level objective
Outputs only under reports/studies/p3_p4/ (studies.guard).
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

from src.batch_experiment import select_records  # noqa: E402
from src.config import FEATURE_CONSTRAINTS  # noqa: E402
from src.experiment_data import SPLIT_RANDOM, SPLIT_TEMPORAL, prepare_split  # noqa: E402
from src.model_instability import FamilyConfig, build_family, group_matrix, semantic_groups  # noqa: E402
from src.robustness_metrics import compare_explanations  # noqa: E402
from studies.attack_engine import POLICIES, AttackEngine, AttackSpec  # noqa: E402
from studies.defences import ExplanationMonitor, InputMonitor, train_augmented_xgb  # noqa: E402
from studies.fairwash import fairwash_report, per_reference_attributions  # noqa: E402
from studies.guard import guarded_out  # noqa: E402

BUDGETS = (48, 96, 192, 384)
TOLERANCES = (None, 0.5)


def _log(t0, msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def _row(r, **extra):
    return {**{k: v for k, v in r.items() if not k.startswith("_")}, **extra}


def setup(args):
    split, _, sampling = prepare_split(args.csv, random_seed=args.seed, split=args.split,
                                       gap_fraction=args.gap, attack_cap=args.attack_cap)
    X_tr, y_tr = split["X_train"], split["y_train"]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=args.seed)
    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    return split, sampling, X_fit, y_fit, X_val, y_val, y_true


def pick_records(models, split, y_true, per_class, seed):
    mask = np.all([m.predict(split["X_test"]) == y_true for m in models], axis=0)
    return select_records(split["y_raw_test"], per_class, seed, mask)


def part_p4(args, out, t0):
    split, sampling, X_fit, y_fit, X_val, y_val, y_true = setup(args)
    cfg = FamilyConfig()
    target = build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed, cfg)
    surrogates = {"xgb_other_seed": build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed + 7919, cfg),
                  "rf": build_family("rf", X_fit, y_fit, X_val, y_val, args.seed, cfg)}
    names = list(X_fit.columns)
    G, _ = group_matrix(names, semantic_groups(names))
    chosen = pick_records([target, *surrogates.values()], split, y_true, args.records_per_class, args.seed)
    if args.cap_per_class:
        chosen = chosen.groupby("true_class", sort=False).head(args.cap_per_class).reset_index(drop=True)
    X_test = split["X_test"]
    _log(t0, f"models built; {len(chosen)} records")

    eng = AttackEngine(target, X_fit, FEATURE_CONSTRAINTS, names, group_matrix=G)
    ck = out / "checkpoints_p4"
    ck.mkdir(exist_ok=True)
    for i, rec in enumerate(chosen.itertuples()):
        if (ck / f"{rec.record_pos}_transfer.parquet").exists():
            continue                                   # finished in an earlier (interrupted) run
        grid, transfer = [], []
        x0 = X_test.iloc[rec.record_pos]
        base = dict(record_pos=int(rec.record_pos), true_class=rec.true_class)
        for ti, tol in enumerate(TOLERANCES):
            for b in BUDGETS:
                for pi, pol in enumerate(POLICIES):
                    s = args.seed * 100_000 + rec.record_pos * 100 + ti * 10 + pi
                    grid.append(_row(eng.run(x0, AttackSpec(pol, b, "coupled", tol, seed=s)), **base))
        ctx_t = eng.context(x0)
        for si, (sname, sur) in enumerate(surrogates.items()):
            se = AttackEngine(sur, X_fit, FEATURE_CONSTRAINTS, names, group_matrix=G)
            r = se.run(x0, AttackSpec("greedy", 192, "coupled", None, seed=args.seed * 100_000 + rec.record_pos * 100 + 50 + si))
            xf = pd.DataFrame([r["_final_x"]])
            kept = int(target.predict(xf)[0]) == ctx_t["y0"]
            cmp = compare_explanations(ctx_t["phi0"], target.shap(xf)[0])
            transfer.append({**base, "surrogate": sname, "surrogate_ers": r["ers"], "target_label_kept": kept,
                             "target_ers": cmp["ers"], "target_top5_overlap": cmp["top5_overlap"],
                             "target_margin_change": float(target.score(xf)[0] - ctx_t["m0"])})
        pd.DataFrame(grid).to_parquet(ck / f"{rec.record_pos}_grid.parquet", index=False)
        pd.DataFrame(transfer).to_parquet(ck / f"{rec.record_pos}_transfer.parquet", index=False)
        if (i + 1) % 5 == 0 or i + 1 == len(chosen):
            _log(t0, f"p4 {i + 1}/{len(chosen)} records")
    pos = chosen["record_pos"].tolist()
    pd.concat([pd.read_parquet(ck / f"{p}_grid.parquet") for p in pos], ignore_index=True).to_parquet(
        out / "p4_grid.parquet", index=False)
    pd.concat([pd.read_parquet(ck / f"{p}_transfer.parquet") for p in pos], ignore_index=True).to_parquet(
        out / "p4_transfer.parquet", index=False)

    rng = np.random.RandomState(args.seed)
    refs = X_fit.iloc[rng.choice(len(X_fit), size=min(args.fairwash_pool, len(X_fit)), replace=False)]
    X_eval = X_test.iloc[rng.choice(len(X_test), size=min(200, len(X_test)), replace=False)]
    A = per_reference_attributions(target.models[0], X_eval[names], refs[names])
    fw = fairwash_report(target.models[0], A, refs[names], names, size=min(100, len(refs) // 3), seed=args.seed)
    (out / "p4_fairwash.json").write_text(json.dumps(fw, indent=2), encoding="utf-8")
    _log(t0, f"fairwash: {fw['target_feature']} importance x{fw['importance_ratio']:.3f}, "
             f"rank {fw['target_rank_uniform']} -> {fw['target_rank_biased']}")
    return {"n_records": int(len(chosen)), "sampling": sampling}


def part_p3(args, out, t0):
    split, sampling, X_fit, y_fit, X_val, y_val, y_true = setup(args)
    cfg = FamilyConfig()
    models = {"xgb": build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed, cfg),
              "xgb_seedavg": build_family("xgb_seedavg", X_fit, y_fit, X_val, y_val, args.seed, cfg),
              "xgb_aug": train_augmented_xgb(X_fit, y_fit, FEATURE_CONSTRAINTS, args.seed)}
    names = list(X_fit.columns)
    G, _ = group_matrix(names, semantic_groups(names))
    X_test = split["X_test"]
    acc = {k: float((m.predict(X_test) == y_true).mean()) for k, m in models.items()}
    chosen = pick_records(models.values(), split, y_true, args.records_per_class, args.seed)
    if args.cap_per_class:
        # keep the first records of each class in processing order, so earlier checkpoints stay in the set
        chosen = chosen.groupby("true_class", sort=False).head(args.cap_per_class).reset_index(drop=True)
    rng = np.random.RandomState(args.seed)
    ref = X_val.sample(min(3000, len(X_val)), random_state=args.seed)
    rest = np.setdiff1d(np.arange(len(X_test)), chosen["record_pos"].to_numpy())
    clean = X_test.iloc[rng.choice(rest, size=min(1000, len(rest)), replace=False)]
    mons, thresholds, clean_rows = {}, {}, []
    for k, m in models.items():
        mons[k] = {"explanation": ExplanationMonitor(m).fit(ref), "input": InputMonitor(m).fit(ref)}
        for mk, mon in mons[k].items():
            s = mon(clean)
            thresholds[f"{k}|{mk}"] = float(np.quantile(s, 0.95))
            clean_rows += [{"model": k, "monitor": mk, "score": float(v)} for v in s]
    _log(t0, f"models and monitors ready; accuracy {acc}; {len(chosen)} records")

    ck = out / "checkpoints_p3"
    ck.mkdir(exist_ok=True)
    for i, rec in enumerate(chosen.itertuples()):
        if (ck / f"{rec.record_pos}.parquet").exists():
            continue                                   # finished in an earlier (interrupted) run
        rows = []
        x0 = X_test.iloc[rec.record_pos]
        base = dict(record_pos=int(rec.record_pos), true_class=rec.true_class)
        for mi, (k, m) in enumerate(models.items()):
            eng = AttackEngine(m, X_fit, FEATURE_CONSTRAINTS, names, group_matrix=G)
            runs = []
            for ti, tol in enumerate(TOLERANCES):
                for pi, pol in enumerate(("random", "greedy", "evolutionary")):
                    s = args.seed * 100_000 + rec.record_pos * 100 + mi * 20 + ti * 5 + pi
                    runs.append((eng.run(x0, AttackSpec(pol, 192, "coupled", tol, seed=s)), "standard"))
            ad = AttackEngine(m, X_fit, FEATURE_CONSTRAINTS, names, group_matrix=G,
                              monitor=mons[k]["explanation"], monitor_threshold=thresholds[f"{k}|explanation"])
            runs.append((ad.run(x0, AttackSpec("greedy", 192, "coupled", None,
                                               seed=args.seed * 100_000 + rec.record_pos * 100 + mi * 20 + 15)),
                         "adaptive_explanation_monitor"))
            if k == "xgb":
                runs.append((eng.run(x0, AttackSpec("greedy", 192, "coupled", None, objective="ers_group",
                                                    seed=args.seed * 100_000 + rec.record_pos * 100 + 99)),
                             "group_objective"))
            X0 = pd.DataFrame([x0[names].astype(float)])
            clean_scores = {mk: float(mon(X0)[0]) for mk, mon in mons[k].items()}
            for r, variant in runs:
                xf = pd.DataFrame([r["_final_x"]])
                sc = {f"monitor_{mk}": float(mon(xf, r["_phi"][None, :])[0]) for mk, mon in mons[k].items()}
                rows.append(_row(r, **base, model=k, variant=variant, **sc,
                                 **{f"monitor_{mk}_x0": v for mk, v in clean_scores.items()}))
        pd.DataFrame(rows).to_parquet(ck / f"{rec.record_pos}.parquet", index=False)
        if (i + 1) % 5 == 0 or i + 1 == len(chosen):
            _log(t0, f"p3 {i + 1}/{len(chosen)} records")
    pd.concat([pd.read_parquet(ck / f"{p}.parquet") for p in chosen["record_pos"]], ignore_index=True).to_parquet(
        out / "p3_runs.parquet", index=False)
    pd.DataFrame(clean_rows).to_parquet(out / "p3_monitor_clean.parquet", index=False)
    (out / "p3_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    return {"n_records": int(len(chosen)), "accuracy": acc, "augmentation": models["xgb_aug"].augmentation_,
            "sampling": sampling}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["p3", "p4"], required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--attack-cap", type=int, default=None)
    ap.add_argument("--records-per-class", type=int, default=20)
    ap.add_argument("--fairwash-pool", type=int, default=400)
    ap.add_argument("--cap-per-class", type=int, default=None,
                    help="use at most this many of the selected records per class (earlier checkpoints are reused)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = guarded_out(args.out, "p3_p4")
    t0 = time.time()
    info = part_p4(args, out, t0) if args.part == "p4" else part_p3(args, out, t0)
    meta = {"part": args.part, "args": vars(args), **info, "runtime_seconds": round(time.time() - t0, 1)}
    (out / f"{args.part}_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(t0, f"done -> {out}")


if __name__ == "__main__":
    main()
