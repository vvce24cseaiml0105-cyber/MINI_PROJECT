"""
Seed-level summary of the gap-extension runs (run_gap_extensions).

Usage:
    python -m experiments.summarize_gaps \
        --setting "Tuesday, random split=reports/gaps/tuesday" \
        --setting "Wednesday, temporal split=reports/gaps/wednesday" --out reports/gaps/summary

Writes G1_attack_levels, G2_attack_contrasts, G3_alt_explainers (.csv and .md), tables.md,
and figures attack_levels.(png|pdf) and alt_differences.(png|pdf).
Values are the mean over seeds [min, max]; "k/n" counts seeds whose 95% CI excludes 0.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.build_results_tables import _md  # noqa: E402
from experiments.make_figures import COLORS, INK, MUTED, GRID, _style, _save  # noqa: E402

CONSTRAINTS = ["label only", "|dLogOdds| <= 0.5", "|dLogOdds| <= 0.1"]


def _seed_runs(root: Path):
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "run_metadata.json").exists())


def _load(root: Path, name: str) -> pd.DataFrame:
    frames = []
    for run in _seed_runs(root):
        f = run / name
        if f.exists():
            frames.append(pd.read_csv(f).assign(seed=run.name))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _agg(df: pd.DataFrame, keys) -> pd.DataFrame:
    def f(g):
        n = g["seed"].nunique()
        below = int((g["ci_high"] < 0).sum())
        above = int((g["ci_low"] > 0).sum())
        return pd.Series({"mean_of_seeds": g["mean"].mean(), "min_seed": g["mean"].min(), "max_seed": g["mean"].max(),
                          "n_seeds": n, "below0": below, "above0": above,
                          "n_records": int(g["n_records"].mean()) if "n_records" in g else None})
    return df.groupby(keys, sort=False).apply(f, include_groups=False).reset_index()


def _fmt(r, d=3):
    return (f"{r['mean_of_seeds']:.{d}f} [{r['min_seed']:.{d}f}, {r['max_seed']:.{d}f}]"
            if r["n_seeds"] > 1 else f"{r['mean_of_seeds']:.{d}f}")


def _sig(r):
    n = int(r["n_seeds"])
    return f"{int(r['below0'])}/{n} < 0" if r["mean_of_seeds"] < 0 else f"{int(r['above0'])}/{n} > 0"


def build(settings):
    g1, g2, g3, lv_all, alt_all = [], [], [], [], []
    for name, root in settings:
        root = Path(root)
        lv = _agg(_load(root, "attack_summary.csv"), ["constraint", "mode", "policy", "metric"])
        lv_all.append(lv.assign(setting=name))
        for _, r in lv[lv.metric.isin(["ers", "top5_overlap", "top1_changed", "input_change_norm",
                                       "final_dependency_valid"])].iterrows():
            g1.append({"Setting": name, "Constraint": r["constraint"], "Mode": r["mode"], "Policy": r["policy"],
                       "Metric": r["metric"], "Mean of seeds [min, max]": _fmt(r), "Seeds": int(r["n_seeds"])})
        ct = _agg(_load(root, "attack_contrasts.csv"), ["constraint", "contrast", "within", "metric"])
        for _, r in ct[ct.metric.isin(["ers", "top5_overlap", "top1_changed"])].iterrows():
            g2.append({"Setting": name, "Constraint": r["constraint"], "Contrast": r["contrast"],
                       "Within": r["within"], "Metric": r["metric"], "Difference (mean of seeds [min, max])": _fmt(r),
                       "Seeds with CI excluding 0": _sig(r)})
        al = _agg(_load(root, "alt_summary.csv"), ["mode", "metric"])
        alt_all.append(al.assign(setting=name))
        for _, r in al.iterrows():
            g3.append({"Setting": name, "Comparison": r["mode"], "Metric": r["metric"],
                       "Value (mean of seeds [min, max])": _fmt(r),
                       "Seeds with CI excluding 0": _sig(r) if "matched" in r["mode"] else ""})
    return (pd.DataFrame(g1), pd.DataFrame(g2), pd.DataFrame(g3),
            pd.concat(lv_all, ignore_index=True), pd.concat(alt_all, ignore_index=True))


def fig_attack(lv: pd.DataFrame, out: Path, metric="ers"):
    settings = list(dict.fromkeys(lv["setting"]))
    fig, axes = plt.subplots(1, len(settings), figsize=(5.2 * len(settings), 3.6), sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, s in zip(axes[0], settings):
        d = lv[(lv.setting == s) & (lv.metric == metric)]
        for k, (mode, pol) in enumerate([("single", "random"), ("single", "guided"),
                                         ("coupled", "random"), ("coupled", "guided")]):
            p = d[(d["mode"] == mode) & (d["policy"] == pol)].set_index("constraint").reindex(CONSTRAINTS)
            x = [i + (k - 1.5) * 0.15 for i in range(len(CONSTRAINTS))]
            ax.errorbar(x, p["mean_of_seeds"], yerr=[p["mean_of_seeds"] - p["min_seed"], p["max_seed"] - p["mean_of_seeds"]],
                        fmt="o" if mode == "single" else "s", color=COLORS[mode], markersize=7,
                        markerfacecolor=COLORS[mode] if pol == "guided" else "white", markeredgewidth=1.6,
                        capsize=2, elinewidth=1.1, linestyle="none",
                        label=f"{'Unconstrained' if mode == 'single' else 'Dependency-constrained'}, "
                              f"{'explanation-directed search' if pol == 'guided' else 'random walk'}")
        ax.set_xticks(range(len(CONSTRAINTS)), ["Label kept", "|Δlog-odds| ≤ 0.5", "|Δlog-odds| ≤ 0.1"])
        ax.set_title(s, fontsize=10, color=INK, loc="left")
        _style(ax)
    axes[0, 0].set_ylabel("Final ERS vs. original explanation\n(mean of seeds; bars: seed range)", fontsize=9, color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8.5)
    _save(fig, out / "attack_levels")


ALT_SHOW = [("shap_ers", "SHAP · ERS"), ("shap_top5", "SHAP · top-5 overlap"),
            ("lime_crn_ers", "LIME · ERS (same seed)"), ("lime_crn_top5", "LIME · top-5 (same seed)"),
            ("cf_jaccard", "Counterfactual · feature-set Jaccard"), ("cf_same_first", "Counterfactual · same first feature")]


def fig_alt(al: pd.DataFrame, out: Path):
    d = al[al["mode"] == "coupled - single (matched)"]
    settings = list(dict.fromkeys(d["setting"]))
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(ALT_SHOW) * len(settings) + 1.4), constrained_layout=True)
    labels, y = [], 0
    for m, lab in ALT_SHOW:
        for s in settings:
            r = d[(d.metric == m) & (d.setting == s)]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(r["mean_of_seeds"], y, xerr=[[r["mean_of_seeds"] - r["min_seed"]], [r["max_seed"] - r["mean_of_seeds"]]],
                            fmt="D", color=INK, markersize=6, capsize=3, elinewidth=1.2)
                labels.append(f"{lab}\n{s}")
                y += 1
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Coupled − single on matched slots (mean of seeds; bars: seed range)", fontsize=9, color=MUTED)
    ax.set_title("Dependency-consistent perturbation across explanation paradigms", fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    _save(fig, out / "alt_differences")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", action="append", required=True)
    ap.add_argument("--out", default="reports/gaps/summary")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g1, g2, g3, lv, al = build([tuple(s.split("=", 1)) for s in args.setting])
    md = ["# Gap-extension tables", "",
          "Mean over seeds [min, max over seeds]. Seed-level 95% cluster-bootstrap CIs are in each seed folder.", ""]
    for name, df in (("G1_attack_levels", g1), ("G2_attack_contrasts", g2), ("G3_alt_explainers", g3)):
        df.to_csv(out / f"{name}.csv", index=False)
        md += [f"## {name}", "", _md(df), ""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    fig_attack(lv, out)
    fig_alt(al, out)
    print("written to", out)


if __name__ == "__main__":
    main()
