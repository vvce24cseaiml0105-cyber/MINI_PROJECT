"""
Phase 7: how stable are the headline results across independent pipeline seeds?

Each seed re-samples the BENIGN subset, re-splits train/test, retrains the model, picks new
test records and draws new candidate values, so seed-to-seed spread covers the whole
pipeline, not just the bootstrap. Seeds are NOT pooled into one interval (the runs share
the same attack flows, so they are not independent samples of the population); each seed's
own 95% CI is shown, and the summary counts how many seeds agree in sign.

Usage: python -m experiments.summarize_seeds reports/phase7 [--out reports/phase7/summary]
       (reads every sub-folder containing run_metadata.json)

Writes:
    seeds_long.csv       every comparison x metric x seed (paired and size-adjusted)
    seeds_summary.csv    per comparison x metric: mean / sd / min / max of the seed estimates,
                         number of seeds whose CI is entirely below / above zero
    seeds_coverage.csv   per condition: cell coverage and mean metric for every seed
    seeds_forest.png/pdf E2 - E1 (matched cells, size-adjusted) per seed and metric
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.robustness_profiles import metric_file, METRICS  # noqa: E402
from experiments.make_figures import INK, MUTED, GRID, METRIC_NAME, _style, _save  # noqa: E402


def load_runs(root: Path):
    runs = sorted(d for d in root.iterdir() if d.is_dir() and (d / "run_metadata.json").exists())
    if not runs:
        raise SystemExit(f"No runs with run_metadata.json under {root}")
    return runs


def collect(runs):
    long_rows, cov_rows = [], []
    for run in runs:
        meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
        seed = meta["split"]["random_seed"]
        metrics = meta.get("metrics", ["ers"])
        for m in metrics:
            pd_file = run / metric_file("paired_differences", m)
            if pd_file.exists():
                for _, r in pd.read_csv(pd_file).iterrows():
                    long_rows.append({"seed": seed, "source": "matched cells", "metric": m, "a": r["a"], "b": r["b"],
                                      "estimate": r["mean_diff_b_minus_a"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                      "n_cells_matched": r["n_cells_matched"], "n_records": r["n_records_matched"]})
            prof = run / metric_file("profile_overall", m)
            if prof.exists():
                for _, r in pd.read_csv(prof).iterrows():
                    cov_rows.append({"seed": seed, "metric": m, "label": r["label"], "condition": r["condition"],
                                     "cell_coverage": r["cell_coverage"], "mean": r[f"mean_{m}"],
                                     "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                     "held_out_accuracy": meta["model"]["held_out_accuracy"]})
        cs = run / "change_size_summary.csv"
        if cs.exists():
            for _, r in pd.read_csv(cs).iterrows():
                long_rows.append({"seed": seed, "source": "size-adjusted", "metric": r["metric"], "a": r["a"], "b": r["b"],
                                  "estimate": r["adjusted_diff_b_minus_a"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                  "n_cells_matched": None, "n_records": None})
    return pd.DataFrame(long_rows), pd.DataFrame(cov_rows)


def summarise(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["source", "metric", "a", "b"], sort=False)
    out = g["estimate"].agg(n_seeds="count", mean_of_seeds="mean", sd_between_seeds="std",
                            min_seed="min", max_seed="max").reset_index()
    below = g.apply(lambda d: int((d["ci_high"] < 0).sum()), include_groups=False).rename("n_seeds_ci_below_0")
    above = g.apply(lambda d: int((d["ci_low"] > 0).sum()), include_groups=False).rename("n_seeds_ci_above_0")
    return out.merge(below.reset_index(), on=["source", "metric", "a", "b"]) \
              .merge(above.reset_index(), on=["source", "metric", "a", "b"])


def forest(long: pd.DataFrame, out: Path):
    head = long[long["a"].str.startswith("E1") & long["b"].str.startswith("E2")]
    metrics = [m for m in METRICS if m in set(head["metric"])]
    if not metrics:
        return
    seeds = sorted(head["seed"].unique())
    sources = ["matched cells", "size-adjusted"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 0.32 * len(seeds) * 2 + 2.2),
                             sharey=True, constrained_layout=True)
    axes = [axes] if len(metrics) == 1 else axes
    marker = {"matched cells": "o", "size-adjusted": "D"}
    for ax, m in zip(axes, metrics):
        ytick, ylab = [], []
        y = 0
        for src in sources:
            for s in seeds:
                r = head[(head["metric"] == m) & (head["source"] == src) & (head["seed"] == s)]
                if len(r) and pd.notna(r.iloc[0]["estimate"]):
                    r = r.iloc[0]
                    lo = r["estimate"] - r["ci_low"] if pd.notna(r["ci_low"]) else 0
                    hi = r["ci_high"] - r["estimate"] if pd.notna(r["ci_high"]) else 0
                    ax.errorbar(r["estimate"], y, xerr=[[lo], [hi]], fmt=marker[src], color=INK, markersize=5,
                                capsize=2.5, elinewidth=1.2)
                ytick.append(y)
                ylab.append(f"{src}, seed {s}")
                y += 1
            y += 0.6
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(ytick, ylab, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(METRIC_NAME.get(m, m), fontsize=10, color=INK, loc="left")
        ax.set_xlabel("E2 − E1 (95% CI)", fontsize=9, color=MUTED)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.suptitle("Coupled/enhanced (E2) minus single/basic (E1), label kept — each seed is a full pipeline rerun",
                 fontsize=10, color=INK, x=0.01, ha="left")
    _save(fig, out / "seeds_forest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    long, cov = collect(load_runs(root))
    long.to_csv(out / "seeds_long.csv", index=False)
    cov.to_csv(out / "seeds_coverage.csv", index=False)
    summ = summarise(long)
    summ.to_csv(out / "seeds_summary.csv", index=False)
    forest(long, out)
    print(f"{long['seed'].nunique()} seeds -> {out}")


if __name__ == "__main__":
    main()
