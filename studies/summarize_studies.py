"""
Cross-seed summaries of the new studies (P1, P3, P4, P5, P6, P7) -> reports/studies/summary/.

    python -m studies.summarize_studies

Each table: mean over seeds [min, max]; where a seed-level 95 % record-bootstrap CI exists,
"k/n" counts seeds whose CI excludes 0. Settings without finished runs are skipped.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.build_results_tables import _md  # noqa: E402
from studies.defences import auc  # noqa: E402
from studies.guard import STUDY_REPORTS, output_dir  # noqa: E402

SETTINGS = {"tuesday": "Tuesday, random split", "wednesday": "Wednesday, temporal split",
            "thursday_web": "Thursday web attacks, random split", "friday_ddos": "Friday DDoS, random split",
            "friday_portscan": "Friday PortScan, random split", "friday_bot": "Friday bot, random split",
            "tuesday_local": "Tuesday, random split (local-model subset)"}


def rng(s, d=3, signed=False):
    s = pd.Series(s).dropna()
    if not len(s):
        return ""
    f = f"{{:{'+' if signed else ''}.{d}f}}"
    return f.format(s.mean()) if len(s) == 1 else f"{f.format(s.mean())} [{f.format(s.min())}, {f.format(s.max())}]"


def kn(g):
    lo, hi, n = int((g["ci_high"] < 0).sum()), int((g["ci_low"] > 0).sum()), len(g)
    return f"{lo}/{n} < 0" if g["mean"].mean() < 0 else f"{hi}/{n} > 0"


def seeds(study, setting, pattern):
    return sorted(glob.glob(str(STUDY_REPORTS / study / setting / "seed_*" / pattern)))


def p1(study="p1_realisability"):
    rates, eff = [], []
    for key, name in SETTINGS.items():
        metas = [json.loads(Path(f).read_text()) for f in seeds(study, key, "study_metadata.json")]
        if not metas:
            continue
        for mode in ("single", "coupled", "coupled_repaired"):
            rates.append({"Setting": name, "Mode": mode, "Packet-realisable": rng([m["realisable_rate"][mode] for m in metas]),
                          "Seeds": len(metas)})
        e = pd.concat([pd.read_csv(f).assign(seed=Path(f).parent.name) for f in seeds(study, key, "effects.csv")])
        e = e[~e.contrast.str.startswith("level") & (e.metric == "ers")]
        for (sub, con), g in e.groupby(["subset", "contrast"], sort=False):
            eff.append({"Setting": name, "Candidates": sub, "Contrast": con, "ERS difference": rng(g["mean"], 4, True),
                        "Seeds": kn(g)})
    return pd.DataFrame(rates), pd.DataFrame(eff)


def p4():
    grid, tr, fw = [], [], []
    for key, name in SETTINGS.items():
        files = seeds("p3_p4", key, "p4_grid.parquet")
        if not files:
            continue
        G = pd.concat([pd.read_parquet(f).assign(seed=Path(f).parent.name) for f in files])
        G["Constraint"] = G.margin_tolerance.map(lambda t: "label kept" if pd.isna(t) else f"|dlog-odds| <= {t:g}")
        per = G.groupby(["Constraint", "budget", "policy", "seed"])[["ers", "top5_overlap", "top1_changed"]].mean().reset_index()
        for (c, b, p), g in per.groupby(["Constraint", "budget", "policy"]):
            grid.append({"Setting": name, "Constraint": c, "Budget": b, "Policy": p, "ERS": rng(g["ers"]),
                         "Top-5": rng(g["top5_overlap"]), "Top-1 changed": rng(g["top1_changed"])})
        T = pd.concat([pd.read_parquet(f).assign(seed=Path(f).parent.name) for f in seeds("p3_p4", key, "p4_transfer.parquet")])
        per = T.groupby(["surrogate", "seed"])[["target_label_kept", "target_ers", "surrogate_ers"]].mean().reset_index()
        for s, g in per.groupby("surrogate"):
            tr.append({"Setting": name, "Surrogate": s, "Target label kept": rng(g["target_label_kept"]),
                       "ERS on surrogate": rng(g["surrogate_ers"]), "ERS on target": rng(g["target_ers"])})
        for f in seeds("p3_p4", key, "p4_fairwash.json"):
            d = json.loads(Path(f).read_text())
            fw.append({"Setting": name, "Seed": Path(f).parent.name, **d})
    return pd.DataFrame(grid), pd.DataFrame(tr), pd.DataFrame(fw)


def p3():
    att, mon = [], []
    for key, name in SETTINGS.items():
        files = seeds("p3_p4", key, "p3_runs.parquet")
        if not files:
            continue
        R = pd.concat([pd.read_parquet(f).assign(seed=Path(f).parent.name) for f in files])
        C = pd.concat([pd.read_parquet(f).assign(seed=Path(f).parent.name) for f in seeds("p3_p4", key, "p3_monitor_clean.parquet")])
        R["Constraint"] = R.margin_tolerance.map(lambda t: "label kept" if pd.isna(t) else f"|dlog-odds| <= {t:g}")
        per = R.groupby(["model", "variant", "policy", "Constraint", "seed"])[["ers", "ers_group", "top5_overlap"]].mean().reset_index()
        for (m, v, p, c), g in per.groupby(["model", "variant", "policy", "Constraint"], sort=False):
            att.append({"Setting": name, "Detector": m, "Variant": v, "Policy": p, "Constraint": c,
                        "ERS": rng(g["ers"]), "ERS (group level)": rng(g["ers_group"]), "Top-5": rng(g["top5_overlap"])})
        for (m, s), g in R.groupby(["model", "seed"]):
            std = g[(g.variant == "standard") & (g.Constraint == "label kept")]
            pos = std[std.policy.isin(["greedy", "evolutionary"])]
            rw = std[std.policy == "random"]
            for mk in ("explanation", "input"):
                neg = C[(C.model == m) & (C.monitor == mk) & (C.seed == s)]["score"]
                mon.append({"Setting": name, "Detector": m, "Monitor": mk, "seed": s,
                            "AUC attacked vs clean": auc(pos[f"monitor_{mk}"], neg),
                            "AUC attacked vs random walk": auc(pos[f"monitor_{mk}"], rw[f"monitor_{mk}"]),
                            "AUC random walk vs clean": auc(rw[f"monitor_{mk}"], neg)})
    M = pd.DataFrame(mon)
    if len(M):
        M = M.groupby(["Setting", "Detector", "Monitor"], sort=False).agg(
            **{c: (c, lambda s: rng(s)) for c in ("AUC attacked vs clean", "AUC attacked vs random walk",
                                                   "AUC random walk vs clean")}).reset_index()
    return pd.DataFrame(att), M


def p5():
    rows, q = [], []
    for key, name in SETTINGS.items():
        files = seeds("p5_query_validity", key, "summary.csv")
        if not files:
            continue
        S = pd.concat([pd.read_csv(f).assign(seed=Path(f).parent.name) for f in files])
        for (v, qty, m), g in S.groupby(["variant", "quantity", "metric"], sort=False):
            rows.append({"Setting": name, "Variant": v, "Quantity": qty, "Metric": m,
                         "Value": rng(g["mean"], 3, qty.startswith("coupled")),
                         "Seeds": kn(g) if qty.startswith("coupled") else ""})
        for f in seeds("p5_query_validity", key, "study_metadata.json"):
            d = json.loads(Path(f).read_text())
            for v, s in d["query_validity"].items():
                q.append({"Setting": name, "Seed": Path(f).parent.name, "Variant": v,
                          "Rule-breaking queries": s["rule_breaking_share"]})
    return pd.DataFrame(rows), pd.DataFrame(q)


def p6():
    base = STUDY_REPORTS / "p6_transfer" / "rules"
    if not (base / "rule_transfer.csv").exists():
        return pd.DataFrame(), pd.DataFrame(), {}
    T = pd.read_csv(base / "rule_transfer.csv")
    piv = T.pivot_table(index="rule", columns="day", values="violation_rate").reindex(columns=list(dict.fromkeys(T.day)))
    piv = (piv * 100).round(3).reset_index()
    E = pd.read_csv(base / "mined_rule_transfer.csv")
    mined = E.groupby("day", sort=False).agg(rules=("violation_rate", "size"),
                                              violated_over_0_1pct=("violation_rate", lambda s: int((s > 1e-3).sum())),
                                              max_violation=("violation_rate", "max")).reset_index()
    return piv, mined, json.loads((base / "study_metadata.json").read_text())


def p7():
    rows = []
    for key, name in SETTINGS.items():
        files = seeds("p7_llm", key, "summary.csv")
        if not files:
            continue
        S = pd.concat([pd.read_csv(f).assign(seed=Path(f).parent.name) for f in files])
        for (nar, mode), g in S.groupby(["narrator", "mode"], sort=False):
            rows.append({"Setting": name, "Narrator": nar, "Perturbation": mode, "Seeds": g["seed"].nunique(),
                         "Cited in SHAP top-k": rng(g["cited_in_shap_topk"]),
                         "Cited-feature stability": rng(g["cited_jaccard"]),
                         "Same first feature": rng(g["same_first_feature"].astype(float)),
                         "SHAP top-5 overlap": rng(g["shap_top5_overlap"])})
    return pd.DataFrame(rows)


def main():
    out = output_dir("summary")
    md = ["# New studies: cross-seed tables", "",
          "Mean over seeds [min, max]; 'k/n' = seeds whose 95% record-bootstrap CI excludes 0.", ""]
    tables = {}
    tables["P1_realisability_rates"], tables["P1_effects"] = p1()
    tables["P6_new_days_realisability"], tables["P6_new_days_effects"] = p1("p6_transfer")
    tables["P4_attack_grid"], tables["P4_transfer"], tables["P4_fairwash"] = p4()
    tables["P3_attacks_by_defence"], tables["P3_monitors"] = p3()
    tables["P5_explainers"], tables["P5_query_validity"] = p5()
    tables["P7_narratives"] = p7()
    piv, mined, meta = p6()
    tables["P6_rule_violation_pct_by_day"], tables["P6_mined_rule_transfer"] = piv, mined
    for name, df in tables.items():
        if df is None or not len(df):
            continue
        df.to_csv(out / f"{name}.csv", index=False)
        md += [f"## {name}", "", _md(df), ""]
    if meta:
        md += ["## P6_mining", "", f"Mined on {meta['mine_day']}: {meta['n_mined']} rules {meta['mined_by_kind']}.",
               "", "Hand-written identities rediscovered: " +
               ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in meta["rediscovered_hand_rules"].items()), ""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("written", out, "with", [k for k, v in tables.items() if v is not None and len(v)])


if __name__ == "__main__":
    main()
