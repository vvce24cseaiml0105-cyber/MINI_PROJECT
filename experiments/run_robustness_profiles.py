"""
Phase 4 batch run: robustness profiles across dependency and confidence conditions.

Usage (from the project root):
    python -m experiments.run_robustness_profiles --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv \
        --records-per-class 50 --candidates 10 --out reports/phase4

Writes to --out:
    run_metadata.json         sampling counts, preprocessing summary, model accuracy, config
    candidates.parquet        one row per candidate (both perturbation modes)
    profile_overall.csv       E1-E4 at every tolerance
    profile_by_class.csv      the same per true traffic class
    profile_by_group.csv      the same per feature group
    paired_differences.csv    matched-cell comparisons between conditions
    change_size_bins.csv      E1 vs E2 (and E3 vs E4) within bins of input-change size
    change_size_summary.csv   size-adjusted differences (direct standardisation over the bins)
ERS files use the names above; cosine and top-5 overlap get a suffix, e.g. profile_overall_cosine.csv.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment_data import prepare_split, SPLIT_RANDOM, SPLIT_TEMPORAL  # noqa: E402
from src.model_training import IDSModelTrainer  # noqa: E402
from src.explainability import SHAPExplainerManager  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.batch_experiment import BatchConfig, run_batch, DEFAULT_FEATURES  # noqa: E402
from src.robustness_profiles import (Condition, standard_conditions, profile, paired_difference,  # noqa: E402
                                     change_size_profile, metric_file, METRICS)
from src.config import CONFIDENCE_TOLERANCES, MARGIN_TOLERANCES  # noqa: E402


def comparisons():
    e1 = Condition("E1", "single", "basic")
    e2 = Condition("E2", "coupled", "enhanced")
    out = [(e1, e2)]
    for scale, tols in (("probability", CONFIDENCE_TOLERANCES), ("log-odds", MARGIN_TOLERANCES)):
        for t in tols:
            out.append((e1, Condition("E3", "single", "basic", scale, t)))
            out.append((e2, Condition("E4", "coupled", "enhanced", scale, t)))
    return out


def size_comparisons():
    """Single vs coupled pairs at matching confidence settings, for the change-size control."""
    out = [(Condition("E1", "single", "basic"), Condition("E2", "coupled", "enhanced"))]
    out += [(Condition("E3", "single", "basic", "log-odds", t), Condition("E4", "coupled", "enhanced", "log-odds", t))
            for t in MARGIN_TOLERANCES]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--records-per-class", type=int, default=50)
    ap.add_argument("--candidates", type=int, default=10)
    ap.add_argument("--benign-ratio", type=float, default=1.0)
    ap.add_argument("--attack-cap", type=int, default=None,
                    help="max unique flows kept per attack class (random sample); default keeps all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM,
                    help="random: stratified random split; temporal: per-class blocked split by file row order")
    ap.add_argument("--gap", type=float, default=0.05, help="temporal split: share of each class purged at the boundary")
    ap.add_argument("--metrics", default=",".join(METRICS),
                    help="comma-separated: " + ", ".join(METRICS))
    ap.add_argument("--out", default="reports/phase4")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    split, prep, sampling = prepare_split(args.csv, random_seed=args.seed, split=args.split,
                                          benign_ratio=args.benign_ratio, gap_fraction=args.gap,
                                          attack_cap=args.attack_cap)
    trainer = IDSModelTrainer()
    trainer.train(split["X_train"], split["y_train"])
    y_pred = trainer.predict(split["X_test"])
    accuracy = float((y_pred == split["y_test"].to_numpy()).mean())
    shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
    exp = PerturbationExperiment(trainer, shap_mgr, split["X_train"])

    config = BatchConfig(features=DEFAULT_FEATURES, records_per_class=args.records_per_class,
                         n_candidates=args.candidates, random_seed=args.seed)
    last = [time.time()]

    def progress(done, total):
        if time.time() - last[0] > 30 or done == total:
            last[0] = time.time()
            print(f"  {done}/{total} runs ({100 * done / total:.0f}%), {time.time() - t0:.0f}s elapsed", flush=True)

    cands = run_batch(exp, split["X_test"], split["y_raw_test"], config, progress)
    cands.to_parquet(out / "candidates.parquet", index=False)

    conds = standard_conditions()
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    for metric in metrics:
        kw = dict(metric=metric, n_boot=args.n_boot, seed=args.seed)
        profile(cands, conds, **kw).to_csv(out / metric_file("profile_overall", metric), index=False)
        profile(cands, conds, by=["true_class"], **kw).to_csv(out / metric_file("profile_by_class", metric), index=False)
        profile(cands, conds, by=["feature_group"], **kw).to_csv(out / metric_file("profile_by_group", metric), index=False)
        pd.DataFrame([paired_difference(cands, a, b, **kw) for a, b in comparisons()])             .to_csv(out / metric_file("paired_differences", metric), index=False)
        print(f"  profiles written for {metric}", flush=True)

    # Change-size control: single vs coupled within bins of how far the input moved
    bins_all, summaries = [], []
    for a, b in size_comparisons():
        for metric in metrics:
            bins, summ = change_size_profile(cands, a, b, metric=metric, n_boot=args.n_boot, seed=args.seed)
            if not bins.empty:
                bins_all.append(bins.rename(columns={f"mean_{metric}_a": "mean_a", f"mean_{metric}_b": "mean_b"})
                                .assign(a=a.label, b=b.label, metric=metric))
            summaries.append(summ)
    if bins_all:
        pd.concat(bins_all, ignore_index=True).to_csv(out / "change_size_bins.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "change_size_summary.csv", index=False)

    meta = {
        "source_csv": str(args.csv),
        "sampling": sampling,
        "preprocessing": {k: v for k, v in prep.items() if k != "raw_attack_distribution"},
        "split": {"method": args.split, "n_train": split["n_train"], "n_test": split["n_test"], "random_seed": args.seed,
                  "test_class_counts": split["y_raw_test"].value_counts().to_dict()},
        "model": {"hyperparameters": trainer.hyperparameters, "held_out_accuracy": accuracy,
                  "n_features": len(trainer.feature_names_)},
        "batch_config": config.to_dict(),
        "n_candidates_logged": int(len(cands)),
        "n_records": int(cands["record_pos"].nunique()),
        "metrics": metrics,
        "top5_tie_rate": float(cands["top5_tie"].dropna().astype(bool).mean()) if "top5_tie" in cands else None,
        "runtime_seconds": round(time.time() - t0, 1),
        "notes": [
            "Class balance altered on purpose (see sampling.note); accuracy is not a deployment estimate.",
            "Only correctly classified test records are perturbed (batch_config.correctly_classified_only).",
            "Intervals: 95% percentile cluster bootstrap over records.",
            "Change-size bins: quantiles of input_change_norm (sum over features of |change| / training std, i.e. L1 in std units).",
        ],
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
