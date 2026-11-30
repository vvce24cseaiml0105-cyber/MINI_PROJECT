"""
Proposal P2: model-induced vs input-induced explanation instability (src/model_instability.py).

For one pipeline seed:
  1. split the data; hold out 20 % of the training partition as validation (used only to select
     the diverse ensemble); every family is fitted on the same remaining 80 %;
  2. build each family twice (instances A and B, independent training randomness);
  3. select correctly classified test records (correct under every family A instance);
  4. generate the same candidates as the main experiment (12 features x n candidates per record)
     under single and coupled perturbation; coupled candidates must be feasible and introduce
     no dependency-rule failure;
  5. explain originals and perturbed flows with every family A instance (exact TreeSHAP);
  6. noise floor: explanations of the same clean records by instance A vs instance B.

Usage:
    python -m experiments.run_model_instability --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv \
        --seed 42 --out reports/model_instability/tuesday/seed_42

Writes candidates.parquet, noise_floor.parquet, levels.csv, dependency_effect.csv,
family_contrasts.csv, noise_floor.csv, concentration.csv, run_metadata.json.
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

from src.experiment_data import prepare_split, SPLIT_RANDOM, SPLIT_TEMPORAL  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.batch_experiment import select_records, DEFAULT_FEATURES  # noqa: E402
from src.coupled_perturbation import coupled_perturb  # noqa: E402
from src.network_constraints import evaluate_rules, STATUS_FAIL  # noqa: E402
from src.validation import validate_feature_value_constraint  # noqa: E402
from src.gap_analysis import cluster_mean_ci  # noqa: E402
from src.model_instability import (FAMILIES, FamilyConfig, build_family, semantic_groups,  # noqa: E402
                                   correlation_groups, group_matrix, pair_metrics, concentration)

METRICS = ("ers", "cosine", "top5_overlap", "ers_semantic", "ers_corrgroup", "within_group_share")


def _log(t0, msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


class _Names:
    """Minimal stand-in for IDSModelTrainer: PerturbationExperiment only needs feature names here."""
    def __init__(self, names):
        self.feature_names_ = list(names)


def generate_candidates(exp, X_test, chosen, features, n_cand, seed):
    """Perturbed flows for every (record, feature, candidate, mode); same seeds as run_batch."""
    names = exp.feature_names
    meta, rows, base_fail = [], [], {}
    for rec in chosen.itertuples():
        x = X_test.iloc[rec.record_pos][names].astype(float)
        base_fail[rec.record_pos] = evaluate_rules(pd.DataFrame([x])).iloc[0] == STATUS_FAIL
        for f_idx, f in enumerate(features):
            s = seed + 1000 * rec.record_pos + f_idx
            values = exp.generate_candidate_values(f, float(x[f]), n_candidates=n_cand, random_seed=s)
            for c_idx, v in enumerate(values):
                ok, _ = validate_feature_value_constraint(f, v, exp.constraints)
                if not ok:
                    continue
                y = x.copy()
                y[f] = v
                rows.append(y)
                meta.append((rec.record_pos, rec.true_class, f, c_idx, "single"))
                cp = coupled_perturb(x, f, v)
                if cp.feasible:
                    rows.append(cp.record[names].astype(float))
                    meta.append((rec.record_pos, rec.true_class, f, c_idx, "coupled"))
    P = pd.DataFrame(rows).reset_index(drop=True)[names].astype(float)
    M = pd.DataFrame(meta, columns=["record_pos", "true_class", "feature", "candidate_idx", "mode"])
    # coupled candidates must not introduce a rule failure (differential check, vectorised)
    status = (evaluate_rules(P) == STATUS_FAIL)
    pre = pd.DataFrame([base_fail[r].reindex(status.columns).to_numpy() for r in M["record_pos"]],
                       columns=status.columns)
    introduced = (status.to_numpy() & ~pre.to_numpy().astype(bool)).any(axis=1)
    M["dependency_valid"] = ~introduced
    keep = (M["mode"] == "single") | M["dependency_valid"]
    orig = X_test.iloc[M["record_pos"].to_numpy()][names].astype(float).reset_index(drop=True)
    M["input_change_norm"] = ((P - orig).abs() / exp.feature_scale_.reindex(names)).sum(axis=1)
    return P[keep.to_numpy()].reset_index(drop=True), M[keep.to_numpy()].reset_index(drop=True)


def cell_table(df, metric):
    """Mean of `metric` per (family, mode, record, feature) cell over eligible candidates."""
    return (df.dropna(subset=[metric]).groupby(["family", "mode", "record_pos", "feature"], sort=False)[metric]
            .mean().rename("value").reset_index())


def summarise(df, n_boot, seed):
    levels, effects, contrasts = [], [], []
    for m in METRICS:
        cells = cell_table(df, m)
        for (fam, mode), g in cells.groupby(["family", "mode"], sort=False):
            levels.append({"family": fam, "mode": mode, "metric": m,
                           **cluster_mean_ci(g["value"], g["record_pos"], n_boot, seed)})
        w = cells.pivot_table(index=["family", "record_pos", "feature"], columns="mode", values="value").dropna()
        w["diff"] = w["coupled"] - w["single"]
        w = w.reset_index()
        for fam, g in w.groupby("family", sort=False):
            effects.append({"family": fam, "metric": m, "n_cells": len(g),
                            **cluster_mean_ci(g["diff"], g["record_pos"], n_boot, seed)})
        d = w.pivot_table(index=["record_pos", "feature"], columns="family", values="diff").dropna()
        for fam in d.columns:
            if fam == "xgb":
                continue
            dd = (d[fam] - d["xgb"]).reset_index()
            contrasts.append({"family": fam, "vs": "xgb", "metric": m,
                              **cluster_mean_ci(dd[0], dd["record_pos"], n_boot, seed)})
    return pd.DataFrame(levels), pd.DataFrame(effects), pd.DataFrame(contrasts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--attack-cap", type=int, default=None)
    ap.add_argument("--records-per-class", type=int, default=50)
    ap.add_argument("--n-candidates", type=int, default=10)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m-candidates", type=int, default=30)
    ap.add_argument("--corr-threshold", type=float, default=0.9)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="reports/model_instability/run")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split, _, sampling = prepare_split(args.csv, random_seed=args.seed, split=args.split,
                                       gap_fraction=args.gap, attack_cap=args.attack_cap)
    X_tr, y_tr, X_test = split["X_train"], split["y_train"], split["X_test"]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr,
                                                  random_state=args.seed)
    names = list(X_tr.columns)
    cfg = FamilyConfig(k=args.k, m_candidates=args.m_candidates)
    fam_a, fam_b = {}, {}
    for name in FAMILIES:
        fam_a[name] = build_family(name, X_fit, y_fit, X_val, y_val, args.seed, cfg)
        fam_b[name] = build_family(name, X_fit, y_fit, X_val, y_val, args.seed + 7919, cfg)
        _log(t0, f"built {name} (A and B)")

    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    acc = {n: float((f.predict(X_test) == y_true).mean()) for n, f in fam_a.items()}
    mask = np.all([fam_a[n].predict(X_test) == y_true for n in FAMILIES], axis=0)
    chosen = select_records(split["y_raw_test"], args.records_per_class, args.seed, mask)
    _log(t0, f"accuracy {acc}; {len(chosen)} records")

    exp = PerturbationExperiment(_Names(names), None, X_fit)
    P, M = generate_candidates(exp, X_test, chosen, DEFAULT_FEATURES, args.n_candidates, args.seed)
    _log(t0, f"{len(P)} perturbed flows ({(M['mode'] == 'coupled').sum()} coupled, dependency-valid)")

    G_sem, _ = group_matrix(names, semantic_groups(names))
    corr = correlation_groups(X_fit, args.corr_threshold)
    G_cor, cor_labels = group_matrix(names, corr)
    X0 = X_test.iloc[chosen["record_pos"].to_numpy()][names].astype(float).reset_index(drop=True)
    pos_index = {p: i for i, p in enumerate(chosen["record_pos"])}
    rows_idx = M["record_pos"].map(pos_index).to_numpy()

    frames, kept = [], {}
    for name, fam in fam_a.items():
        phi0, phiP = fam.shap(X0), fam.shap(P)
        y0, yP = fam.predict(X0), fam.predict(P)
        kept[name] = yP == y0[rows_idx]
        pm = pair_metrics(phi0[rows_idx], phiP, G_sem, G_cor)
        frames.append(pd.concat([M.assign(family=name, label_kept=kept[name]), pm], axis=1))
        _log(t0, f"explained {name}")
    allk = np.all(list(kept.values()), axis=0)
    cand = pd.concat(frames, ignore_index=True)
    cand["label_kept_all"] = np.tile(allk, len(FAMILIES))
    cand.to_parquet(out / "candidates.parquet", index=False)

    elig = cand[cand["label_kept_all"]]
    levels, effects, contrasts = summarise(elig, args.n_boot, args.seed)
    levels.to_csv(out / "levels.csv", index=False)
    effects.to_csv(out / "dependency_effect.csv", index=False)
    contrasts.to_csv(out / "family_contrasts.csv", index=False)

    nf_rows, conc = [], []
    sample = X_test.sample(min(len(X_test), 3000), random_state=args.seed)
    for name in FAMILIES:
        pm = pair_metrics(fam_a[name].shap(X0), fam_b[name].shap(X0), G_sem, G_cor)
        nf_rows.append(pd.concat([chosen.reset_index(drop=True), pm], axis=1).assign(family=name))
        for inst, fam in (("A", fam_a[name]), ("B", fam_b[name])):
            conc.append({"family": name, "instance": inst, "concentration_corrgroups": concentration(fam.shap(sample), G_cor)})
    nf = pd.concat(nf_rows, ignore_index=True)
    nf.to_parquet(out / "noise_floor.parquet", index=False)
    nf_sum = [{"family": n, "metric": m, **cluster_mean_ci(g[m].astype(float), g["record_pos"], args.n_boot, args.seed)}
              for n, g in nf.groupby("family", sort=False) for m in METRICS]
    pd.DataFrame(nf_sum).to_csv(out / "noise_floor.csv", index=False)
    pd.DataFrame(conc).to_csv(out / "concentration.csv", index=False)

    sizes = pd.Series(corr).value_counts()
    meta = {
        "source_csv": str(args.csv), "sampling": sampling,
        "split": {"method": args.split, "n_fit": len(X_fit), "n_val": len(X_val), "n_test": len(X_test), "seed": args.seed},
        "accuracy": acc, "n_records": int(len(chosen)),
        "records_per_class": chosen["true_class"].value_counts().to_dict(),
        "n_perturbed": int(len(P)), "n_coupled": int((M["mode"] == "coupled").sum()),
        "label_kept_rate": {n: float(k.mean()) for n, k in kept.items()}, "label_kept_all_rate": float(allk.mean()),
        "family_config": vars(cfg), "diverse_selection": getattr(fam_a["xgb_diverse"], "selection_", None),
        "correlation_groups": {"threshold": args.corr_threshold, "n_groups": int(len(sizes)),
                               "n_multi_feature_groups": int((sizes > 1).sum()),
                               "largest": int(sizes.max())},
        "notes": ["Primary analysis uses candidates whose label is kept under every family (matched).",
                  "Intervals: 95 % percentile cluster bootstrap over records.",
                  "RF SHAP is on the probability scale, XGBoost on log-odds; ERS, cosine and top-5 are scale-free."],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(t0, f"done -> {out}")


if __name__ == "__main__":
    main()
