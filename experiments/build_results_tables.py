"""
Phase 9: paper-ready headline tables across experiment settings.

Usage:
    python -m experiments.build_results_tables \
        --setting "Tuesday, random split=reports/phase7" \
        --setting "Tuesday, temporal split=reports/phase8/tuesday" \
        --setting "Wednesday, temporal split=reports/phase8/wednesday" \
        --out reports/paper_tables

Each setting is a folder of seed runs (sub-folders with run_metadata.json). For every setting
the script runs the seed summary, then writes, per table, one Markdown and one CSV file:

    T1_conditions      mean metric and cell coverage per condition (mean over seeds, [min, max])
    T2_dependency      E2 - E1 on matched cells and size-adjusted, per metric
    T3_confidence      E3 - E1 and E4 - E2 at each tolerance (matched cells), ERS and top-5
    T4_runs            per-run facts: records, candidates, accuracy, classes

Numbers are summaries of seed-level estimates; each seed's own 95% cluster-bootstrap CI is
in the seed summary files. "k/n seeds" counts seeds whose CI excludes zero in the stated sign.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.summarize_seeds import load_runs, collect, summarise  # noqa: E402

COND_ORDER = ["E1: single, basic, label only", "E2: coupled, enhanced, label only"] + [
    f"{e}: {m}, {d}, |dLogOdds| <= {t:g}" for e, m, d in (("E3", "single", "basic"), ("E4", "coupled", "enhanced"))
    for t in (0.1, 0.25, 0.5)] + [
    f"{e}: {m}, {d}, |dP| <= {t:g}" for e, m, d in (("E3", "single", "basic"), ("E4", "coupled", "enhanced"))
    for t in (0.01, 0.02, 0.05)]


def _rng(mean, lo, hi, d=4):
    if pd.isna(mean):
        return "N/A"
    return f"{mean:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if pd.notna(lo) and lo != hi else f"{mean:.{d}f}"


def _signs(r):
    n = int(r["n_seeds"])
    if r["mean_of_seeds"] < 0:
        return f"{int(r['n_seeds_ci_below_0'])}/{n} < 0"
    return f"{int(r['n_seeds_ci_above_0'])}/{n} > 0"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines)


def build(settings):
    t1, t2, t3, t4 = [], [], [], []
    for name, root in settings:
        runs = load_runs(Path(root))
        long, cov = collect(runs)
        summ = summarise(long)
        # T1: conditions
        c = cov.groupby(["metric", "label"]).agg(mean=("mean", "mean"), lo=("mean", "min"), hi=("mean", "max"),
                                                 cov=("cell_coverage", "mean"), cov_lo=("cell_coverage", "min"),
                                                 cov_hi=("cell_coverage", "max")).reset_index()
        for label in COND_ORDER:
            row = {"Setting": name, "Condition": label}
            for m, short in (("ers", "ERS"), ("top5_overlap", "Top-5"), ("cosine", "Cosine")):
                r = c[(c["metric"] == m) & (c["label"] == label)]
                row[short] = _rng(r.iloc[0]["mean"], r.iloc[0]["lo"], r.iloc[0]["hi"]) if len(r) else "N/A"
            r = c[(c["metric"] == "ers") & (c["label"] == label)]
            row["Cell coverage"] = (f"{r.iloc[0]['cov']:.1%} [{r.iloc[0]['cov_lo']:.1%}, {r.iloc[0]['cov_hi']:.1%}]"
                                    if len(r) else "N/A")
            if len(r):
                t1.append(row)
        # T2: dependency effect
        for src in ("matched cells", "size-adjusted"):
            for m in ("ers", "top5_overlap", "cosine"):
                r = summ[(summ["source"] == src) & (summ["metric"] == m) & summ["a"].str.startswith("E1")
                         & summ["b"].str.startswith("E2")]
                if len(r):
                    r = r.iloc[0]
                    t2.append({"Setting": name, "Estimate": src, "Metric": m,
                               "E2 − E1 (mean of seeds [min, max])": _rng(r["mean_of_seeds"], r["min_seed"], r["max_seed"]),
                               "Seeds with CI excluding 0": _signs(r)})
        # T3: confidence effect
        sub = summ[(summ["source"] == "matched cells") & summ["b"].str.match(r"E[34]") & summ["metric"].isin(["ers", "top5_overlap"])]
        for _, r in sub.iterrows():
            t3.append({"Setting": name, "Metric": r["metric"],
                       "Comparison": f"{r['b'].split(':')[0]} − {r['a'].split(':')[0]}",
                       "Filter": r["b"].split(", ")[-1],
                       "Difference (mean of seeds [min, max])": _rng(r["mean_of_seeds"], r["min_seed"], r["max_seed"]),
                       "Seeds with CI excluding 0": _signs(r)})
        # T4: runs
        for run in runs:
            meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
            t4.append({"Setting": name, "Seed": meta["split"]["random_seed"],
                       "Split": meta["split"].get("method", "random"),
                       "Train / test": f"{meta['split']['n_train']:,} / {meta['split']['n_test']:,}",
                       "Held-out accuracy": f"{meta['model']['held_out_accuracy']:.4%}",
                       "Records": meta["n_records"], "Candidates": f"{meta['n_candidates_logged']:,}",
                       "Attack cap": (f"{meta['sampling']['attack_cap']:,}"
                                      if meta["sampling"].get("attack_cap") else "none"),
                       "Classes (sampled)": ", ".join(f"{k} {v:,}" for k, v in meta["sampling"]["sampled_per_class"].items())})
    return {"T1_conditions": pd.DataFrame(t1), "T2_dependency": pd.DataFrame(t2),
            "T3_confidence": pd.DataFrame(t3), "T4_runs": pd.DataFrame(t4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", action="append", required=True, help='"Name=path/to/seed/folders"')
    ap.add_argument("--out", default="reports/paper_tables")
    args = ap.parse_args()
    settings = [tuple(s.split("=", 1)) for s in args.setting]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = build(settings)
    md = ["# Headline tables", "",
          "Values: mean over seeds [min, max over seeds]. Each seed is a full pipeline rerun (sample, split, model, "
          "records, candidates). Seed-level 95% cluster-bootstrap CIs are in each setting's summary folder.", ""]
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        md += [f"## {name}", "", _md(df), ""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {len(tables)} tables -> {out}")


if __name__ == "__main__":
    main()
