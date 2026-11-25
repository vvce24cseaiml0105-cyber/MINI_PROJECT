"""
Publication figures from a robustness-profile results folder.

Usage: python -m experiments.make_figures reports/<run> [--metric ers]

Writes PNG + PDF into <run>/figures/:
    tolerance_profile_<metric>   mean metric vs tolerance (top) and cell coverage (bottom),
                                 probability and log-odds scales side by side
    breakdown_class_<metric>     E1 vs E2 by traffic class (dot + 95% CI)
    breakdown_group_<metric>     E1 vs E2 by feature group
    change_size_<metric>         E1 vs E2 within bins of input-change size (top) and the
                                 per-bin difference with 95% CI (bottom)
Robustness and coverage are separate panels (never a second y-axis). Colours: validated
two-slot categorical pair on white (CVD dE 24.7, contrast >= 3:1); series are also
distinguished by marker shape so identity never rests on colour alone.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.robustness_profiles import metric_file  # noqa: E402

COLORS = {"single": "#2a78d6", "coupled": "#eb6834"}
MARKERS = {"single": "o", "coupled": "s"}
NAMES = {"single": "Single feature, basic checks (E1/E3)", "coupled": "Coupled, enhanced checks (E2/E4)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SCALES = (("probability", "Probability scale  |ΔP(attack)| ≤ t"), ("log-odds", "Log-odds scale  |Δlog-odds| ≤ t"))


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def tolerance_profile(overall: pd.DataFrame, metric: str, out: Path):
    mcol = f"mean_{metric}"
    # sharey="row": both scales on one y-range so the panels can be compared directly
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [2.2, 1]}, constrained_layout=True)
    ref = overall[overall["scale"].isna()]
    for c, (scale, title) in enumerate(SCALES):
        top, bot = axes[0, c], axes[1, c]
        prof = overall[overall["scale"] == scale]
        for mode in ("single", "coupled"):
            p = prof[prof["mode"] == mode].sort_values("tolerance")
            x = [i + (-0.06 if mode == "single" else 0.06) for i in range(len(p))]   # dodge overlapping CIs
            yerr = [(p[mcol] - p["ci_low"]).fillna(0), (p["ci_high"] - p[mcol]).fillna(0)]
            top.errorbar(x, p[mcol], yerr=yerr, color=COLORS[mode], marker=MARKERS[mode], markersize=7,
                         markeredgecolor="white", markeredgewidth=1.5, linewidth=2, capsize=3, elinewidth=1.3,
                         label=NAMES[mode])
            r = ref[ref["mode"] == mode]
            if len(r) and pd.notna(r.iloc[0][mcol]):
                top.axhline(r.iloc[0][mcol], color=COLORS[mode], linewidth=1, linestyle=(0, (4, 3)))
                top.annotate(f"{r.iloc[0]['condition']} label only", xy=(len(p) - 1, r.iloc[0][mcol]),
                             xytext=(4, 3), textcoords="offset points", fontsize=8, color=MUTED, ha="left")
            bot.plot(x, p["cell_coverage"] * 100, color=COLORS[mode], marker=MARKERS[mode], markersize=6,
                     markeredgecolor="white", markeredgewidth=1.2, linewidth=2)
            bot.set_xticks(list(range(len(p))), [f"{t:g}" for t in p["tolerance"]])
        top.set_title(title, fontsize=10, color=INK, loc="left")
        top.set_ylabel(f"Mean {METRIC_NAME.get(metric, metric)} (95% CI)", fontsize=9, color=MUTED)
        bot.set_ylabel("Cells with ≥1\neligible candidate (%)", fontsize=9, color=MUTED)
        bot.set_ylim(0, 105)
        bot.set_xlabel("Tolerance t", fontsize=9, color=MUTED)
        for ax in (top, bot):
            _style(ax)
            ax.set_xlim(-0.3, len(prof[prof["mode"] == "single"]) - 0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=9)
    _save(fig, out / f"tolerance_profile_{metric}")


def breakdown(frame: pd.DataFrame, gcol: str, metric: str, title: str, out: Path, name: str):
    mcol = f"mean_{metric}"
    sub = frame[frame["scale"].isna()]
    groups = sorted(sub[gcol].unique())
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(groups) + 1.6), constrained_layout=True)
    for k, mode in enumerate(("single", "coupled")):
        d = sub[sub["mode"] == mode].set_index(gcol).reindex(groups)
        y = [i + (k - 0.5) * 0.28 for i in range(len(groups))]
        ax.errorbar(d[mcol], y, xerr=[(d[mcol] - d["ci_low"]).fillna(0), (d["ci_high"] - d[mcol]).fillna(0)],
                    fmt=MARKERS[mode], color=COLORS[mode], markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, capsize=3, elinewidth=1.3, linestyle="none", label=NAMES[mode].split(" (")[0])
    n_rec = sub.groupby(gcol)["n_records_eligible"].max().reindex(groups)
    ax.set_yticks(range(len(groups)), [f"{g}\n{int(n)} record{'s' if n != 1 else ''}" if pd.notna(n) else g
                                       for g, n in zip(groups, n_rec)])
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean {METRIC_NAME.get(metric, metric)}, label kept (95% CI)", fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    _save(fig, out / name)


METRIC_NAME = {"ers": "ERS", "cosine": "cosine similarity", "top5_overlap": "top-5 overlap"}


def change_size(bins: pd.DataFrame, metric: str, out: Path, a_prefix="E1", b_prefix="E2"):
    sub = bins[(bins["metric"] == metric) & bins["a"].str.startswith(a_prefix) & bins["b"].str.startswith(b_prefix)]
    if sub.empty:
        return
    sub = sub.sort_values("bin")
    x = list(range(len(sub)))
    edge = lambda v: "0" if v < 1e-3 else f"{v:.2g}"  # noqa: E731
    ticks = [(f"≥ {edge(lo)}" if i == len(sub) - 1 else f"{edge(lo)}–{edge(hi)}") + f"\nn = {na:,} / {nb:,}"
             for i, (lo, hi, na, nb) in enumerate(zip(sub["size_low"], sub["size_high"], sub["n_a"], sub["n_b"]))]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.6, 1]}, constrained_layout=True)
    for side, mode in (("a", "single"), ("b", "coupled")):
        top.plot([i + (-0.05 if mode == "single" else 0.05) for i in x], sub[f"mean_{side}"], color=COLORS[mode],
                 marker=MARKERS[mode], markersize=7, markeredgecolor="white", markeredgewidth=1.5, linewidth=2,
                 label=NAMES[mode].split(" (")[0])
    top.set_ylabel(f"Mean {METRIC_NAME.get(metric, metric)}", fontsize=9, color=MUTED)
    name = METRIC_NAME.get(metric, metric)
    top.set_title(f"{name[0].upper() + name[1:]} at matched input-change size "
                  f"({a_prefix} vs {b_prefix}, label kept)", fontsize=10, color=INK, loc="left")
    d = sub["diff_b_minus_a"]
    bot.axhline(0, color=MUTED, linewidth=1)
    bot.errorbar(x, d, yerr=[(d - sub["diff_ci_low"]).fillna(0), (sub["diff_ci_high"] - d).fillna(0)],
                 fmt="D", color=INK, markersize=6, capsize=3, elinewidth=1.3, linestyle="none")
    bot.set_ylabel(f"{b_prefix} − {a_prefix}\n(95% CI)", fontsize=9, color=MUTED)
    bot.set_xticks(x, ticks)
    bot.set_xlabel("Input-change size bin (sum of |Δ| / training std; quantiles of pooled candidates)\n"
                   f"n = candidates {a_prefix} / {b_prefix}",
                   fontsize=9, color=MUTED)
    for ax in (top, bot):
        _style(ax)
    fig.legend(*top.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    _save(fig, out / f"change_size_{metric}")


def _save(fig, stem: Path):
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--metric", default="ers")
    args = ap.parse_args()
    run = Path(args.run_dir)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    m = args.metric
    overall = pd.read_csv(run / metric_file("profile_overall", m))
    tolerance_profile(overall, m, out)
    breakdown(pd.read_csv(run / metric_file("profile_by_class", m)), "true_class", m,
              "E1 vs E2 by traffic class", out, f"breakdown_class_{m}")
    breakdown(pd.read_csv(run / metric_file("profile_by_group", m)), "feature_group", m,
              "E1 vs E2 by feature group", out, f"breakdown_group_{m}")
    if (run / "change_size_bins.csv").exists():
        change_size(pd.read_csv(run / "change_size_bins.csv"), m, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
