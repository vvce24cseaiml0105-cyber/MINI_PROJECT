"""
Results document for the new studies: docs/studies/results/New_Studies_P1_P8_Results.(docx|pdf).
Tables are read from reports/studies/summary (python -m studies.summarize_studies); the P4 figure
is drawn from the per-seed attack grids. Writes only through studies.guard.

    python -m studies.make_studies_report
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Cm, Inches  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.docx_to_pdf import convert  # noqa: E402
from experiments.make_gap_report import bullet, caption, para, table, MUTED  # noqa: E402
from experiments.make_literature_survey import styled_document  # noqa: E402
from studies.guard import STUDY_REPORTS, doc_path, output_dir  # noqa: E402
from studies import report_text as T  # noqa: E402

SUM = STUDY_REPORTS / "summary"


def csv(name):
    p = SUM / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def rows(df, cols):
    return [[str(r[c]) if pd.notna(r[c]) else "" for c in cols] for _, r in df.iterrows()]


def short(s):
    return str(s).split(",")[0]


def fig_p4(out: Path):
    files = glob.glob(str(STUDY_REPORTS / "p3_p4" / "*" / "seed_*" / "p4_grid.parquet"))
    if not files:
        return None
    G = pd.concat([pd.read_parquet(f).assign(setting=Path(f).parent.parent.name, seed=Path(f).parent.name) for f in files])
    G["tol"] = G.margin_tolerance.map(lambda t: "label kept" if pd.isna(t) else f"|Δlog-odds| ≤ {t:g}")
    settings = sorted(G.setting.unique(), key=lambda s: ["tuesday", "wednesday"].index(s) if s in ("tuesday", "wednesday") else 9)
    tols = ["label kept", "|Δlog-odds| ≤ 0.5"]
    fig, axes = plt.subplots(len(settings), 2, figsize=(9, 3.1 * len(settings)), sharey=True, squeeze=False,
                             constrained_layout=True)
    colors = {"random": "#7f7f7f", "greedy": "#1F4E79", "evolutionary": "#B9770E", "multi_edit": "#7D3C98"}
    for i, s in enumerate(settings):
        for j, t in enumerate(tols):
            ax = axes[i, j]
            d = G[(G.setting == s) & (G.tol == t)].groupby(["policy", "budget", "seed"])["ers"].mean().reset_index()
            for pol, g in d.groupby("policy"):
                m = g.groupby("budget")["ers"].agg(["mean", "min", "max"])
                ax.plot(m.index, m["mean"], marker="o", color=colors.get(pol, "k"), label=pol)
                ax.fill_between(m.index, m["min"], m["max"], color=colors.get(pol, "k"), alpha=0.15)
            ax.set_xscale("log", base=2)
            ax.set_xticks([48, 96, 192, 384], ["48", "96", "192", "384"])
            ax.set_title(f"{s.capitalize()} · {t}", fontsize=9, loc="left")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("Final ERS (1 = unchanged)", fontsize=8)
            if i == len(settings) - 1:
                ax.set_xlabel("Query budget", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    p = out / "p4_budget_curves.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def section(doc, title, intro=None):
    doc.add_heading(title, level=1)
    if intro:
        para(doc, intro)


def labelled(doc, items):
    for label, text in items:
        para(doc, f"**{label}.** {text}")


def build():
    out_fig = output_dir("results_figures")
    doc = styled_document()
    doc.add_paragraph(T.TITLE, style="Title")
    para(doc, T.SUBTITLE, size=10, color=MUTED, space_after=10)

    section(doc, "1. Summary")
    for b in T.SUMMARY:
        bullet(doc, b)

    section(doc, "2. Earlier publications are not overwritten", T.PROTECTION)

    # P1
    section(doc, "3. P1 — Are dependency-consistent flows realisable as packets?")
    labelled(doc, T.P1_METHOD)
    r = csv("P1_realisability_rates")
    if len(r):
        caption(doc, "Table 1. Share of perturbed flows that are packet-realisable (no statistic block made infeasible).")
        table(doc, ["Setting", "Mode", "Packet-realisable", "Seeds"], rows(r.assign(Setting=r.Setting.map(short)),
              ["Setting", "Mode", "Packet-realisable", "Seeds"]), [3.6, 4.0, 5.0, 2.0])
    e = csv("P1_effects")
    if len(e):
        caption(doc, "Table 2. Dependency effect (ERS, matched cells) on all label-kept candidates and on realisable candidates only.")
        table(doc, ["Setting", "Candidates", "Contrast", "ERS difference", "Seeds"],
              rows(e.assign(Setting=e.Setting.map(short)), ["Setting", "Candidates", "Contrast", "ERS difference", "Seeds"]),
              [2.4, 3.0, 4.0, 4.6, 2.6])
    for b in T.P1_FINDINGS:
        bullet(doc, b)

    section(doc, "4. P2 — Model-induced vs input-induced instability", T.P2)

    # P3
    section(doc, "5. P3 — Defending explanations")
    labelled(doc, T.P3_METHOD)
    a = csv("P3_attacks_by_defence")
    if len(a):
        sel = a[(a.Constraint == "label kept") & (a.Policy.isin(["random", "greedy", "evolutionary"]))]
        caption(doc, "Table 3. Final explanation similarity after attacks on each detector (192 queries, label kept). "
                     "Lower = attack more successful.")
        table(doc, ["Setting", "Detector", "Variant", "Policy", "ERS", "ERS (group)", "Top-5"],
              rows(sel.assign(Setting=sel.Setting.map(short)), ["Setting", "Detector", "Variant", "Policy", "ERS",
                                                                "ERS (group level)", "Top-5"]),
              [1.9, 2.3, 3.3, 2.1, 2.4, 2.4, 2.2])
    m = csv("P3_monitors")
    if len(m):
        caption(doc, "Table 4. Monitor ROC-AUC (mean over seeds [min, max]).")
        table(doc, ["Setting", "Detector", "Monitor", "Attacked vs clean", "Attacked vs random walk", "Random walk vs clean"],
              rows(m.assign(Setting=m.Setting.map(short)), ["Setting", "Detector", "Monitor", "AUC attacked vs clean",
                                                            "AUC attacked vs random walk", "AUC random walk vs clean"]),
              [1.9, 2.3, 2.2, 3.3, 3.3, 3.3])
    for b in T.P3_FINDINGS:
        bullet(doc, b)

    # P4
    section(doc, "6. P4 — Stronger, query-matched explanation attacks")
    labelled(doc, T.P4_METHOD)
    f = fig_p4(out_fig)
    if f:
        doc.add_picture(str(f), width=Inches(6.3))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(doc, "Figure 1. Final ERS against query budget for four search policies (dependency-consistent edits); "
                  "lines: mean over seeds; bands: seed range.", size=9, color=MUTED)
    t = csv("P4_transfer")
    if len(t):
        caption(doc, "Table 5. Transfer: attacks crafted on a surrogate detector, evaluated on the target (192 queries, label kept).")
        table(doc, ["Setting", "Surrogate", "Target label kept", "ERS on surrogate", "ERS on target"],
              rows(t.assign(Setting=t.Setting.map(short)), ["Setting", "Surrogate", "Target label kept", "ERS on surrogate",
                                                            "ERS on target"]), [2.4, 3.2, 3.6, 3.6, 3.6])
    fw = csv("P4_fairwash")
    if len(fw):
        caption(doc, "Table 6. Biased-background fairwashing of interventional TreeSHAP (global importance of the top feature).")
        fw2 = fw.assign(Setting=fw.Setting.map(short), ratio=fw.importance_ratio.map(lambda v: f"{v:.3f}"),
                        rank=fw.target_rank_uniform.astype(str) + " → " + fw.target_rank_biased.astype(str),
                        ks=fw.ks_p_biased_vs_uniform_outputs.map(lambda v: f"{v:.2g}"))
        table(doc, ["Setting", "Seed", "Target feature", "Importance ratio", "Rank", "KS p (outputs)"],
              rows(fw2, ["Setting", "Seed", "target_feature", "ratio", "rank", "ks"]), [2.2, 1.8, 4.2, 2.8, 2.2, 3.4])
    for b in T.P4_FINDINGS:
        bullet(doc, b)

    # P5
    section(doc, "7. P5 — Valid inputs and valid explainer queries")
    labelled(doc, T.P5_METHOD)
    q = csv("P5_query_validity")
    if len(q):
        qq = q.groupby(["Setting", "Variant"], sort=False)["Rule-breaking queries"].mean().reset_index()
        qq["Rule-breaking queries"] = qq["Rule-breaking queries"].map(lambda v: f"{v:.1%}")
        caption(doc, "Table 7. Share of the explainer's own queries that break the dependency rules (mean over seeds).")
        table(doc, ["Setting", "Variant", "Rule-breaking queries"], rows(qq.assign(Setting=qq.Setting.map(short)),
              ["Setting", "Variant", "Rule-breaking queries"]), [3.4, 5.0, 4.6])
    x = csv("P5_explainers")
    if len(x):
        sel = x[(x.Metric.isin(["ers", "cosine"])) & (x.Quantity.isin(["coupled - single", "noise floor", "agreement with TreeSHAP"]))]
        caption(doc, "Table 8. Explainers with standard vs repaired queries: dependency effect, noise floor, agreement with exact TreeSHAP.")
        table(doc, ["Setting", "Variant", "Quantity", "Metric", "Value", "Seeds"],
              rows(sel.assign(Setting=sel.Setting.map(short)), ["Setting", "Variant", "Quantity", "Metric", "Value", "Seeds"]),
              [2.0, 3.0, 4.0, 1.6, 4.0, 2.0])
    for b in T.P5_FINDINGS:
        bullet(doc, b)

    # P6
    section(doc, "8. P6 — Transfer to new capture days and data-mined rules")
    labelled(doc, T.P6_METHOD)
    v = csv("P6_rule_violation_pct_by_day")
    if len(v):
        mx = v.set_index("rule").max().reset_index()
        mx.columns = ["Day", "Max violation (%)"]
        mx["Used to design the rules"] = mx.Day.isin(["Tuesday", "Wednesday", "Thursday web attacks", "Friday DDoS"]).map(
            {True: "yes", False: "no"})
        caption(doc, "Table 9. Largest violation rate of any of the 32 hand-written rules on each capture day.")
        table(doc, ["Day", "Max violation (%)", "Used to design the rules"], rows(mx, list(mx.columns)), [5.0, 4.0, 5.0])
    mt = csv("P6_mined_rule_transfer")
    if len(mt):
        caption(doc, "Table 10. Rules mined on Tuesday (308), evaluated on every day.")
        table(doc, ["Day", "Rules", "Violated in > 0.1 % of flows", "Max violation"],
              rows(mt.assign(max_violation=mt.max_violation.map(lambda z: f"{z:.4f}")),
                   ["day", "rules", "violated_over_0_1pct", "max_violation"]), [5.0, 2.0, 4.6, 3.0])
    ne = csv("P6_new_days_effects")
    if len(ne):
        sel = ne[ne.Contrast == "coupled - single"]
        caption(doc, "Table 11. Dependency effect on capture days not used before (ERS, matched cells).")
        table(doc, ["Setting", "Candidates", "ERS difference", "Seeds"],
              rows(sel, ["Setting", "Candidates", "ERS difference", "Seeds"]), [6.0, 3.4, 4.6, 2.0])
    for b in T.P6_FINDINGS:
        bullet(doc, b)

    section(doc, "9. P7 — Narrative (LLM) explanations")
    labelled(doc, T.P7)
    n7 = csv("P7_narratives")
    if len(n7):
        caption(doc, "Table 12. Narrative explanations: faithfulness and stability of the features they cite "
                     "(mean over seeds [min, max]).")
        table(doc, ["Setting", "Narrator", "Perturbation", "Seeds", "Cited in SHAP top-k", "Cited-feature stability",
                    "Same first feature", "SHAP top-5 overlap"],
              rows(n7.assign(Setting=n7.Setting.map(lambda s: "Tuesday (local-model subset)" if "local" in s else short(s))),
                   ["Setting", "Narrator", "Perturbation", "Seeds",
                   "Cited in SHAP top-k", "Cited-feature stability", "Same first feature", "SHAP top-5 overlap"]),
              [1.8, 1.7, 1.9, 1.2, 2.3, 2.6, 2.4, 2.7])
    section(doc, "10. P8 — Analyst study materials")
    labelled(doc, T.P8)
    section(doc, "11. Limitations")
    for b in T.LIMITATIONS:
        bullet(doc, b)
    section(doc, "12. Reproduction")
    for line in T.REPRO:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        p.paragraph_format.space_after = Cm(0)
    target = doc_path("results", "New_Studies_P1_P8_Results.docx")
    doc.save(target)
    print("written", target, "and", convert(target))


if __name__ == "__main__":
    build()
