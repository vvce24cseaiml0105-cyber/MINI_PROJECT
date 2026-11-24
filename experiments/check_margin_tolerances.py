"""
Phase 9 checks on the log-odds (margin) confidence filter.

1. Tolerance calibration on TRAINING records. The tolerances 0.1 / 0.25 / 0.5 were picked
   from a pilot on test records. This reruns the candidate generator on training records
   only and reports which share of label-kept candidates each tolerance admits, so the
   choice can be justified without looking at test data.

2. Mechanical link to ERS. SHAP additivity gives  margin = E + sum(phi), so
   |delta margin| = |sum(delta phi)| <= ||delta phi||_1. A small |delta margin| is therefore
   partly a constraint on the explanation change itself. This reports the rank correlation
   between |delta margin| and the L1 explanation distance among label-kept candidates of a
   results folder, and how often the bound is tight.

Usage: python -m experiments.check_margin_tolerances --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv \
           --run reports/phase7/seed_42 [--records-per-class 30]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_data import prepare_split  # noqa: E402
from src.model_training import IDSModelTrainer  # noqa: E402
from src.explainability import SHAPExplainerManager  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.batch_experiment import BatchConfig, run_batch, DEFAULT_FEATURES  # noqa: E402
from src.config import MARGIN_TOLERANCES  # noqa: E402


def admitted_shares(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode, g in df.groupby("perturbation_mode"):
        kept = g[g["basic_valid"].fillna(False).astype(bool) & g["label_preserved"].fillna(False).astype(bool)]
        if mode == "coupled":
            kept = kept[kept["dependency_valid"].fillna(False).astype(bool)]
        a = kept["abs_margin_change"].dropna()
        row = {"mode": mode, "n_label_kept": int(len(a)),
               "q50": float(a.quantile(0.5)), "q75": float(a.quantile(0.75)), "q90": float(a.quantile(0.9))}
        for t in MARGIN_TOLERANCES:
            row[f"share_le_{t:g}"] = float((a <= t).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def mechanical_link(df: pd.DataFrame) -> dict:
    ok = df["basic_valid"].fillna(False).astype(bool) & df["label_preserved"].fillna(False).astype(bool)
    d = df.loc[ok, ["abs_margin_change", "l1_distance", "ers"]].dropna()
    d = d[d["l1_distance"] > 0]
    ratio = d["abs_margin_change"] / d["l1_distance"]          # in [0, 1] by additivity
    return {
        "n": int(len(d)),
        "spearman_abs_dmargin_vs_l1": float(d["abs_margin_change"].corr(d["l1_distance"], method="spearman")),
        "spearman_abs_dmargin_vs_ers": float(d["abs_margin_change"].corr(d["ers"], method="spearman")),
        "max_ratio_dmargin_over_l1": float(ratio.max()),
        "median_ratio_dmargin_over_l1": float(ratio.median()),
        "share_ratio_above_0.9": float((ratio > 0.9).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--run", help="results folder with candidates.parquet for the mechanical-link check")
    ap.add_argument("--records-per-class", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/phase9_margin_checks.json")
    args = ap.parse_args()

    split, _, _ = prepare_split(args.csv, random_seed=args.seed)
    trainer = IDSModelTrainer()
    trainer.train(split["X_train"], split["y_train"])
    exp = PerturbationExperiment(trainer, SHAPExplainerManager(trainer.model, trainer.feature_names_), split["X_train"])
    cfg = BatchConfig(features=DEFAULT_FEATURES, records_per_class=args.records_per_class, n_candidates=10,
                      random_seed=args.seed)
    # TRAINING records are perturbed here, never test records
    cands = run_batch(exp, split["X_train"], split["y_raw_train"], cfg)
    shares = admitted_shares(cands)
    print("Tolerance calibration on training records:")
    print(shares.round(4).to_string(index=False))
    result = {"calibration_on_training_records": shares.to_dict(orient="records"),
              "records_per_class": args.records_per_class, "seed": args.seed}
    if args.run:
        link = mechanical_link(pd.read_parquet(Path(args.run) / "candidates.parquet"))
        print("Mechanical link (label-kept candidates):", json.dumps(link, indent=2))
        result["mechanical_link"] = {**link, "run": args.run}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("->", args.out)


if __name__ == "__main__":
    main()
