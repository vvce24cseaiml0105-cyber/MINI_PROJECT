"""
Seed-level summary of proposal P2 runs (run_model_instability).

Usage:
    python -m experiments.summarize_model_instability \
        --setting "Tuesday, random split=reports/model_instability/tuesday" \
        --setting "Wednesday, temporal split=reports/model_instability/wednesday" \
        --out reports/model_instability/summary

Values: mean over seeds [min, max]; "k/n" = seeds whose 95 % record-bootstrap CI excludes 0.
Writes P2_noise_floor, P2_dependency_effect, P2_family_contrasts, P2_concentration (.csv),
tables.md and figure p2_effects.(png|pdf).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.build_results_tables import _md  # noqa: E402
from experiments.make_figures import INK, MUTED, GRID, _style, _save  # noqa: E402

FAMILY_LABEL = {"xgb": "XGBoost (single)", "xgb_seedavg": "XGBoost, seed-averaged (10)",
                "xgb_diverse": "XGBoost, diverse ensemble (DASH-style)", "rf": "Random Forest"}
FAMILY_ORDER = list(FAMILY_LABEL)
FAMILY_COLOR = {"xgb": "#1F4E79", "xgb_seedavg": "#2E86C1", "xgb_diverse": "#7D3C98", "rf": "#B9770E"}


def _runs(root: Path):
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "run_metadata.json").exists())


def _load(root: Path, name: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(r / name).assign(seed=r.name) for r in _runs(root)], ignore_index=True)


def _agg(df, keys, value="mean", with_ci=True):
    def f(g):
        out = {"mean_of_seeds": g[value].mean(), "min_seed": g[value].min(), "max_seed": g[value].max(),
               "n_seeds": g["seed"].nunique()}
        if with_ci:
            out["below0"] = int((g["ci_high"] < 0).sum())
            out["above0"] = int((g["ci_low"] > 0).sum())
        return pd.Series(out)
    return df.groupby(keys, sort=False).apply(f, include_groups=False).reset_index()


def _fmt(r, d=3):
    return (f"{r['mean_of_seeds']:+.{d}f} [{r['min_seed']:+.{d}f}, {r['max_seed']:+.{d}f}]"
            if r["n_seeds"] > 1 else f"{r['mean_of_seeds']:+.{d}f}")


def _lvl(r, d=3):
    return (f"{r['mean_of_seeds']:.{d}f} [{r['min_seed']:.{d}f}, {r['max_seed']:.{d}f}]"
            if r["n_seeds"] > 1 else f"{r['mean_of_seeds']:.{d}f}")


def _sig(r):
    n = int(r["n_seeds"])
    return f"{int(r['below0'])}/{n} < 0" if r["mean_of_seeds"] < 0 else f"{int(r['above0'])}/{n} > 0"


def build(settings):
    nf_t, eff_t, con_t, conc_t, meta_t = [], [], [], [], []
    eff_all, nf_all = [], []
    for name, root in settings:
        root = Path(root)
        nf = _agg(_load(root, "noise_floor.csv"), ["family", "metric"], with_ci=False)
        nf_all.append(nf.assign(setting=name))
        for _, r in nf[nf.metric.isin(["ers", "top5_overlap", "cosine", "ers_corrgroup"])].iterrows():
            nf_t.append({"Setting": name, "Family": FAMILY_LABEL[r.family], "Metric": r.metric,
                         "Clean-flow similarity, instance A vs B": _lvl(r)})
        eff = _agg(_load(root, "dependency_effect.csv"), ["family", "metric"])
        eff_all.append(eff.assign(setting=name))
        for _, r in eff.iterrows():
            eff_t.append({"Setting": name, "Family": FAMILY_LABEL[r.family], "Metric": r.metric,
                          "Coupled − single": _fmt(r), "Seeds": _sig(r)})
        con = _agg(_load(root, "family_contrasts.csv"), ["family", "metric"])
        for _, r in con.iterrows():
            con_t.append({"Setting": name, "Family − single XGBoost": FAMILY_LABEL[r.family], "Metric": r.metric,
                          "Difference in dependency effect": _fmt(r), "Seeds": _sig(r)})
        c = _load(root, "concentration.csv")
        cc = c.groupby("family", sort=False)["concentration_corrgroups"].agg(["mean", "min", "max"]).reset_index()
        for _, r in cc.iterrows():
            conc_t.append({"Setting": name, "Family": FAMILY_LABEL[r.family],
                           "Top-feature share within correlated groups (mean [min, max] over seeds × instances)":
                               f"{r['mean']:.3f} [{r['min']:.3f}, {r['max']:.3f}]"})
        for run in _runs(root):
            m = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
            meta_t.append({"Setting": name, "Seed": run.name, "Records": m["n_records"],
                           "Perturbed flows": m["n_perturbed"], "Label kept by all families": f"{m['label_kept_all_rate']:.1%}",
                           "Accuracy (xgb / seedavg / diverse / rf)": " / ".join(f"{m['accuracy'][k]:.4f}" for k in FAMILY_ORDER),
                           "Correlated groups (multi-feature)": m["correlation_groups"]["n_multi_feature_groups"]})
    return (pd.DataFrame(meta_t), pd.DataFrame(nf_t), pd.DataFrame(eff_t), pd.DataFrame(con_t),
            pd.DataFrame(conc_t), pd.concat(eff_all), pd.concat(nf_all))


def figure(eff, nf, out: Path):
    settings = list(dict.fromkeys(eff["setting"]))
    fig, axes = plt.subplots(1, len(settings), figsize=(5.6 * len(settings), 3.4), sharey=True,
                             constrained_layout=True, squeeze=False)
    metrics = [("ers", "feature level"), ("ers_corrgroup", "correlated-group level")]
    for ax, s in zip(axes[0], settings):
        for k, fam in enumerate(FAMILY_ORDER):
            for j, (m, lab) in enumerate(metrics):
                r = eff[(eff.setting == s) & (eff.family == fam) & (eff.metric == m)]
                if not len(r):
                    continue
                r = r.iloc[0]
                y = k + (j - 0.5) * 0.28
                ax.errorbar(r["mean_of_seeds"], y, xerr=[[r["mean_of_seeds"] - r["min_seed"]], [r["max_seed"] - r["mean_of_seeds"]]],
                            fmt="o" if j == 0 else "s", color=FAMILY_COLOR[fam], markersize=6,
                            markerfacecolor=FAMILY_COLOR[fam] if j == 0 else "white", capsize=2, elinewidth=1.1,
                            label=f"ERS, {lab}" if k == 0 else None)
            n = nf[(nf.setting == s) & (nf.family == fam) & (nf.metric == "ers")]
            if len(n):
                ax.annotate(f"retrain floor ERS {n.iloc[0]['mean_of_seeds']:.3f}", (0, k + 0.36), fontsize=7, color=MUTED,
                            ha="right")
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(range(len(FAMILY_ORDER)), [FAMILY_LABEL[f] for f in FAMILY_ORDER], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(s, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Dependency effect: coupled − single (mean of seeds; bars: range)", fontsize=8.5, color=MUTED)
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8,
               frameon=False)
    _save(fig, out / "p2_effects")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", action="append", required=True)
    ap.add_argument("--out", default="reports/model_instability/summary")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, nf, eff, con, conc, eff_all, nf_all = build([tuple(s.split("=", 1)) for s in args.setting])
    md = ["# P2: model-induced vs input-induced explanation instability", "",
          "Mean over seeds [min, max]. Seed-level 95% cluster-bootstrap CIs are in each seed folder.", ""]
    for name, df in (("P2_runs", meta), ("P2_noise_floor", nf), ("P2_dependency_effect", eff),
                     ("P2_family_contrasts", con), ("P2_concentration", conc)):
        df.to_csv(out / f"{name}.csv", index=False)
        md += [f"## {name}", "", _md(df), ""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    figure(eff_all, nf_all, out)
    print("written to", out)


if __name__ == "__main__":
    main()
