"""
Paper draft for proposal P2 (model-induced vs input-induced explanation instability):
docs/P2_Model_vs_Input_Instability_draft.docx and .pdf.

Tables are built from reports/model_instability (per-seed files and summary), so the draft
always matches the experiment outputs.

Usage:
    python -m experiments.make_p2_paper
"""

import glob
import sys
from pathlib import Path

import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.make_gap_report import para, bullet, table, caption, MUTED  # noqa: E402
from experiments.make_literature_survey import styled_document  # noqa: E402
from experiments.make_recent_docs import REFS as RECENT_REFS  # noqa: E402
from experiments.docx_to_pdf import convert  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "reports" / "model_instability"
SUM = RES / "summary"
OUT = ROOT / "docs" / "P2_Model_vs_Input_Instability_draft.docx"

FAM = {"xgb": "XGBoost (single)", "xgb_seedavg": "XGBoost, seed-averaged (10)",
       "xgb_diverse": "XGBoost, diverse ensemble", "rf": "Random Forest"}
DAYS = {"tuesday": "Tuesday", "wednesday": "Wednesday"}


def per_seed(day, name):
    return pd.concat([pd.read_csv(f).assign(seed=Path(f).parent.name)
                      for f in glob.glob(str(RES / day / "seed_*" / name))], ignore_index=True)


def rng(s, d=3):
    return f"{s.mean():.{d}f} [{s.min():.{d}f}, {s.max():.{d}f}]" if s.nunique() > 1 else f"{s.mean():.{d}f}"


def signed(s, d=3):
    return f"{s.mean():+.{d}f} [{s.min():+.{d}f}, {s.max():+.{d}f}]"


def t_floor():
    rows = []
    for day, dl in DAYS.items():
        nf = per_seed(day, "noise_floor.csv")
        lv = per_seed(day, "levels.csv")
        for f, fl in FAM.items():
            g = nf[nf.family == f].pivot_table(index="seed", columns="metric", values="mean")
            pert = lv[(lv.family == f) & (lv["mode"] == "coupled") & (lv.metric == "ers")]["mean"]
            rows.append([dl, fl, rng(g["ers"]), rng(g["top5_overlap"]), rng(g["cosine"]), rng(pert)])
    return rows


def t_effect():
    rows = []
    for day, dl in DAYS.items():
        ef = per_seed(day, "dependency_effect.csv")
        for f, fl in FAM.items():
            g = ef[ef.family == f]
            def cell(m):
                x = g[g.metric == m]
                k = int((x.ci_high < 0).sum())
                return f"{signed(x['mean'])}; {k}/{len(x)}"
            rows.append([dl, fl, cell("ers"), cell("ers_corrgroup"), cell("top5_overlap"), cell("cosine")])
    return rows


def t_contrast():
    rows = []
    for day, dl in DAYS.items():
        c = per_seed(day, "family_contrasts.csv")
        for f in ("xgb_seedavg", "xgb_diverse", "rf"):
            x = c[(c.family == f) & (c.metric == "ers")]
            k_lo, k_hi = int((x.ci_high < 0).sum()), int((x.ci_low > 0).sum())
            rows.append([dl, FAM[f], signed(x["mean"]), f"{k_lo} < 0, {k_hi} > 0 (of {len(x)})"])
    return rows


def t_mechanism():
    rows = []
    for day, dl in DAYS.items():
        nf = per_seed(day, "noise_floor.csv")
        lv = per_seed(day, "levels.csv")
        cc = per_seed(day, "concentration.csv")
        for f, fl in FAM.items():
            retr = nf[(nf.family == f) & (nf.metric == "within_group_share")]["mean"]
            pert = lv[(lv.family == f) & (lv["mode"] == "coupled") & (lv.metric == "within_group_share")]["mean"]
            conc = cc[cc.family == f]["concentration_corrgroups"]
            rows.append([dl, fl, rng(conc), rng(retr), rng(pert)])
    return rows


def t_runs():
    r = pd.read_csv(SUM / "P2_runs.csv")
    return [[a.split(",")[0], b, c, d, e, f] for a, b, c, d, e, f in
            r[["Setting", "Seed", "Records", "Perturbed flows", "Label kept by all families",
               "Accuracy (xgb / seedavg / diverse / rf)"]].itertuples(index=False)]


TITLE = ("Input or Model? Separating Retraining-Induced from Input-Induced Instability of SHAP "
         "Explanations in Flow-Based Intrusion Detection")
SUB = "Draft manuscript · XAI-IDS project, study P2 · 29 November 2026 · all numbers from reports/model_instability"

ABSTRACT = (
    "Explanation-robustness studies for intrusion detection perturb a flow and measure how much its SHAP "
    "explanation changes. They implicitly attribute that change to the input. Gradient-boosted trees, the "
    "most common tabular detectors, also have a known model-side source of SHAP instability: first-mover bias "
    "concentrates credit on whichever correlated feature the boosting path picks first (Caraker et al., 2026). "
    "We separate the two sources on CICIDS2017 (Tuesday, random split, 3 pipeline seeds; Wednesday, temporal "
    "split, 2 seeds) using four tree-ensemble families explained with exact TreeSHAP: single XGBoost, a "
    "10-seed averaged XGBoost, a diverse XGBoost ensemble in the style of DASH, and Random Forest. Two "
    "findings result. First, retraining alone changes explanations substantially. Two equally accurate "
    "single-XGBoost detectors explain the same clean flow with ERS 0.912 (Tuesday) and 0.858 (Wednesday). "
    "On Tuesday this is lower than the similarity between a flow's explanation and that of its "
    "dependency-consistent perturbation (0.967). Seed averaging raises retraining agreement to 0.968 and "
    "0.948. Second, the drop in similarity caused by dependency-consistent rather than single-feature "
    "perturbation is not a model artefact. It is unchanged by seed averaging (difference +0.001 and +0.002 "
    "in ERS), present in every family and seed (ERS −0.020 to −0.083), and just as large after summing SHAP "
    "within correlated feature groups. For XGBoost, the first-mover signature appears in retraining, where "
    "14–36 % of the explanation change cancels within correlated groups, and only weakly under perturbation "
    "(1–6 %). We "
    "recommend that explanation-robustness studies report a retraining floor next to every perturbation "
    "result, and use seed-averaged detectors when explanations are shown to analysts.")

INTRO = [
    "A local explanation-robustness test for an intrusion detector perturbs a correctly classified flow, keeps "
    "the perturbation if the prediction is preserved, and compares the SHAP attributions before and after "
    "(AL-Essa et al., 2026; Tolay, 2026). Any difference is read as instability with respect to the input. "
    "Our earlier study found that dependency-consistent perturbations, which recompute every derived "
    "CICFlowMeter feature, lower measured similarity relative to single-feature perturbations in every seed "
    "and on two capture days.",
    "A reviewer can reasonably ask whether that drop says anything about the traffic, or only about the "
    "detector. Caraker et al. (2026) show that SHAP values of gradient-boosted trees are path dependent. When "
    "features are correlated, the first one selected gains a self-reinforcing share of importance, so "
    "attributions among correlated features are partly arbitrary. CICFlowMeter features form tightly "
    "correlated groups (durations, inter-arrival totals, byte and packet counts, rates). Coupled perturbations "
    "move such groups together, which could expose this arbitrariness rather than any real change in the "
    "evidence. Rajhans and Khawarey (2026) also report lower explanation stability for XGBoost than for "
    "Random Forest under black-box attacks.",
    "This paper separates the two sources. Contributions:",
]
CONTRIB = [
    "A **retraining floor** for NIDS explanations: how similar explanations of the same flow are across "
    "independently trained, equally accurate detectors. It is reported per family next to perturbation results.",
    "A test of whether the **dependency effect** survives when model randomness is averaged out (seed "
    "averaging), when the ensemble is decorrelated (a DASH-style diverse ensemble), and when trees are built "
    "in parallel rather than sequentially (Random Forest).",
    "A **mechanism check** based on correlated-group aggregation: the share of an explanation change that "
    "cancels within correlated feature groups, and the concentration of importance inside those groups, "
    "applied to both retraining and perturbation.",
]

METHOD = [
    ("Data and splits.", "CICIDS2017 Tuesday (FTP- and SSH-Patator, random stratified split, seeds 42, 7, 123) "
     "and Wednesday (five DoS classes, blocked temporal split with a 5 % purge gap, attack classes capped at "
     "6,000 unique flows, seeds 42 and 7). Preprocessing is fitted on the training partition. 20 % of the "
     "training partition is held out as validation, used only to select the diverse ensemble. Every family is "
     "fitted on the same remaining 80 %."),
    ("Model families.", "(i) XGBoost with the project's default hyperparameters; (ii) the mean margin of 10 "
     "such models that differ only in random seed; (iii) a DASH-style diverse ensemble: 30 XGBoost models with "
     "random hyperparameters and low column subsampling (0.1–0.5), keeping those within 10 % of the best "
     "validation log-loss and choosing 10 by greedy max–min diversity of their importance vectors; "
     "(iv) Random Forest (100 trees, depth ≤ 12) on P(attack). TreeSHAP is linear in the trees, so the "
     "SHAP values of an averaged ensemble are exactly the mean of its members' SHAP values (unit tests "
     "check additivity to the averaged margin)."),
    ("Perturbations.", "For each selected record, 12 features × 10 candidate values drawn from observed "
     "training values. The candidate values and seeds are the same as in the main study. Each candidate is "
     "applied as a single-feature change and as a coupled change that recomputes dependent features. "
     "Coupled candidates must be feasible and must introduce no failure of the 31 validated CICFlowMeter "
     "rules. A candidate is analysed only if every family keeps its prediction (89.6–94.4 % of candidates), "
     "so all families are compared on the same flows."),
    ("Measurements.", "ERS (1 − normalised L1), cosine similarity and top-5 overlap between attribution "
     "vectors. The **retraining floor** compares explanations of the same clean flow from instance A and an "
     "independently trained instance B of the same family. The **dependency effect** is coupled − single on "
     "matched (record, feature) cells. **Group level**: SHAP summed within correlated groups (complete-linkage "
     "clusters with all pairwise |Spearman ρ| ≥ 0.9 on training data; 11–13 multi-feature groups). "
     "**Within-group share**: the fraction of the L1 change that cancels inside groups. "
     "**Concentration**: the top feature's share of its group's mean |SHAP|."),
    ("Statistics.", "Per seed, 95 % percentile cluster bootstrap over records (2,000 resamples). Seeds are "
     "full pipeline reruns and are reported separately: mean [min, max] and the number of seeds whose "
     "interval excludes zero."),
]

RESULTS_1 = ("Retraining changes explanations substantially (Table 2). Two single-XGBoost detectors trained on "
             "the same data with different seeds, both 99.7–100 % accurate, explain the same clean flow with "
             "ERS 0.912 on Tuesday and 0.858 on Wednesday, and with top-5 overlap 0.85 and 0.77. On Tuesday "
             "this agreement is lower than the agreement between a flow's explanation and that of its "
             "dependency-consistent perturbation under one fixed model (0.967). Averaging 10 seeds lifts "
             "retraining agreement to 0.968 and 0.948. The diverse ensemble (0.902, 0.896) and Random Forest "
             "(0.799, 0.802) agree less across retraining: their members, or bootstrap trees, differ more "
             "between instances.")
RESULTS_2 = ("The dependency effect is present in every family, seed and metric on both days (Table 3, "
             "Figure 1). Seed averaging, which removes most retraining variability, leaves it unchanged: the "
             "difference from the single model is +0.001 (Tuesday) and +0.002 (Wednesday) in ERS (Table 4). "
             "Random Forest, whose trees are not fitted sequentially and so cannot have first-mover bias, shows "
             "a larger effect (−0.050 and −0.083). The diverse ensemble changes the effect in different "
             "directions on the two days (−0.010 Tuesday, +0.014 Wednesday). Summing SHAP within correlated "
             "groups does not shrink the effect (ERS −0.021 → −0.021 on Tuesday and −0.059 → −0.059 on "
             "Wednesday for single XGBoost).")
RESULTS_3 = ("Table 5 shows where each kind of change goes. XGBoost concentrates importance within correlated "
             "groups more than Random Forest: the top feature holds 0.70 vs 0.51 of its group on Tuesday, and "
             "0.60 vs 0.52 on Wednesday. The diverse ensemble lowers concentration to 0.55, as reported by "
             "Caraker et al. When a single XGBoost is retrained, 14 % (Tuesday) and 36 % (Wednesday) of the "
             "explanation change cancels within correlated groups, which is the signature of credit moving "
             "between interchangeable features. Under coupled perturbation the same model shows only 1.3 % "
             "and 5.6 %. First-mover bias is visible in the detector, but the dependency effect does not run "
             "through it.")

DISCUSSION = [
    "**The dependency effect reflects the input, not the detector.** The project's main result survives the "
    "most natural model-side explanation. Coupled perturbations change the evidence the detector uses; they "
    "do not merely reshuffle credit among correlated features.",
    "**Robustness studies should report a retraining floor.** An explanation-robustness number for one "
    "trained model is conditional on its seed. Seed-to-seed disagreement is as large as, or larger than, "
    "the perturbation effects usually reported (here, larger on Tuesday). Without the floor, a reader cannot "
    "tell how much of a detector's explanation is stable at all.",
    "**Seed averaging is a cheap mitigation.** Ten seeds cost ten times the training and TreeSHAP time (still "
    "seconds per thousand flows). They halve or better the retraining disagreement, leave accuracy unchanged, "
    "and keep exact attributions. The DASH-style ensemble lowers concentration but did not improve retraining "
    "agreement here, presumably because ten random hyperparameter draws differ more between instances than "
    "ten seeds do.",
    "**Model choice changes the size of measured robustness.** Random Forest explanations are both less "
    "reproducible and more sensitive to consistent perturbation. Comparisons between studies that use "
    "different detectors (e.g. Rajhans & Khawarey, 2026; Tolay, 2026) should be read with this in mind.",
]

LIMITS = [
    "One dataset family (CICIDS2017, two days); 3 + 2 pipeline seeds; 150 and 251 records per seed.",
    "The diverse ensemble keeps 10 of 30 candidates, smaller than in DASH; larger pools could behave "
    "differently.",
    "Random Forest attributions are on the probability scale, XGBoost's on log-odds. ERS, cosine and top-5 "
    "are scale-free, but magnitudes are not compared.",
    "Correlation groups use a 0.9 threshold on training data. Other thresholds, and conditional or "
    "interventional SHAP, are not explored.",
    "Coupled flows are consistent with CICFlowMeter's feature definitions, not shown to be producible from "
    "packets (planned study P1).",
    "Only candidates kept by every family are analysed (89.6–94.4 %). Family-specific eligibility could "
    "shift levels slightly.",
]

REPRO = ["python -m pytest tests/test_model_instability.py -q",
         "bash experiments/p2_launch.sh",
         "python -m experiments.summarize_model_instability --setting \"Tuesday, random split=reports/model_instability/tuesday\" \\",
         "    --setting \"Wednesday, temporal split=reports/model_instability/wednesday\" --out reports/model_instability/summary",
         "python -m experiments.make_p2_paper"]

REFS = [RECENT_REFS[k] for k in ("alessa", "caraker", "elmahmoud", "rajhans", "tolay")] + [
    "Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56–67.",
    "Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. Proceedings of ICISSP, 108–116.",
    "Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: The CICIDS2017 case study. IEEE Security and Privacy Workshops, 7–12.",
]


def build():
    doc = styled_document()
    doc.add_paragraph(TITLE, style="Title")
    para(doc, SUB, size=10, color=MUTED, space_after=10)
    doc.add_heading("Abstract", level=1)
    para(doc, ABSTRACT)

    doc.add_heading("1. Introduction", level=1)
    for t in INTRO:
        para(doc, t)
    for t in CONTRIB:
        bullet(doc, t)

    doc.add_heading("2. Method", level=1)
    for lab, t in METHOD:
        para(doc, f"**{lab}** {t}")
    caption(doc, "Table 1. Runs. Accuracy on the full test partition for each family.")
    table(doc, ["Day", "Seed", "Records", "Perturbed flows", "Kept by all families", "Accuracy (xgb / seedavg / diverse / rf)"],
          t_runs(), [2.0, 2.0, 1.6, 2.4, 2.8, 5.8])

    doc.add_heading("3. Results", level=1)
    doc.add_heading("3.1 Retraining changes explanations", level=2)
    para(doc, RESULTS_1)
    caption(doc, "Table 2. Retraining floor: similarity between explanations of the same clean flow by two "
                 "independently trained instances (mean over seeds [min, max]). Last column, for reference: "
                 "similarity between a flow and its coupled perturbation under one model.")
    table(doc, ["Day", "Family", "ERS", "Top-5 overlap", "Cosine", "ERS, flow vs coupled perturbation"],
          t_floor(), [2.0, 4.0, 2.6, 2.6, 2.6, 2.8])
    doc.add_heading("3.2 The dependency effect survives every model family", level=2)
    para(doc, RESULTS_2)
    caption(doc, "Table 3. Dependency effect (coupled − single, matched cells): mean over seeds [min, max]; "
                 "seeds whose 95 % CI excludes 0.")
    table(doc, ["Day", "Family", "ERS", "ERS, correlated groups", "Top-5 overlap", "Cosine"],
          t_effect(), [1.8, 3.4, 2.9, 2.9, 2.9, 2.7])
    fig = SUM / "p2_effects.png"
    if fig.exists():
        doc.add_picture(str(fig), width=Inches(6.4))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(doc, "Figure 1. Dependency effect per family at feature level (filled) and correlated-group level "
                  "(open); bars span seeds; annotation gives each family's retraining floor (ERS).",
             size=9, color=MUTED)
    caption(doc, "Table 4. Difference in dependency effect between each family and single XGBoost (ERS, matched "
                 "cells; mean over seeds [min, max]).")
    table(doc, ["Day", "Family", "Difference", "Seeds with CI excluding 0"], t_contrast(), [2.2, 5.0, 4.8, 4.6])
    doc.add_heading("3.3 Mechanism: first-mover signature in retraining, not in perturbation", level=2)
    para(doc, RESULTS_3)
    caption(doc, "Table 5. Concentration of importance within correlated groups, and share of the explanation "
                 "change that cancels within groups, for retraining and for coupled perturbation.")
    table(doc, ["Day", "Family", "Top-feature share in group", "Within-group share: retraining",
                "Within-group share: coupled perturbation"], t_mechanism(), [1.8, 4.0, 3.4, 3.7, 3.7])

    doc.add_heading("4. Discussion", level=1)
    for t in DISCUSSION:
        bullet(doc, t)
    doc.add_heading("5. Limitations", level=1)
    for t in LIMITS:
        bullet(doc, t)
    doc.add_heading("6. Conclusion", level=1)
    para(doc, "The drop in SHAP similarity under dependency-consistent perturbation of network flows is a "
              "property of the input, not an artefact of gradient boosting. It persists under seed averaging, "
              "decorrelated ensembles and Random Forest, and it does not take the form of credit moving within "
              "correlated features. Retraining, by contrast, changes explanations as much as or more than "
              "realistic perturbations, and it does show first-mover redistribution. Explanation-robustness "
              "studies for intrusion detection should report this retraining floor and prefer seed-averaged "
              "detectors when explanations are shown to analysts.")
    doc.add_heading("Reproduction", level=1)
    for line in REPRO:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        p.paragraph_format.space_after = Cm(0)
    doc.add_heading("References", level=1)
    for r in REFS:
        p = para(doc, r.replace("[R] ", "").replace("[A] ", ""), size=9.5, space_after=3)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
    doc.save(OUT)
    print("written", OUT, "and", convert(OUT))


if __name__ == "__main__":
    build()
