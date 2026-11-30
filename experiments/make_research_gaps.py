"""
Build docs/Research_Gaps.docx: research gaps for the XAI-IDS explanation-robustness project, derived
from the literature in docs/Literature_Survey.docx (same verified reference list).

Project results quoted here come from reports/paper_tables/tables.md and reports/gaps/summary.

Usage:
    python -m experiments.make_research_gaps
"""

import sys
from pathlib import Path

from docx.shared import Cm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.make_gap_report import add_runs, para, bullet, table, caption, MUTED  # noqa: E402
from experiments.make_literature_survey import styled_document, REFS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "Research_Gaps.docx"

TITLE = "Research Gaps: Explanation Robustness for Machine-Learning Intrusion Detection"
SUBTITLE = "XAI-IDS mini-project · research-gap chapter (draft) · 29 November 2026"

INTRO = [
    "This chapter states the research gaps the project addresses. Each gap is derived from the literature "
    "reviewed in the survey chapter. For each one it describes what existing studies do, what is missing, "
    "why that matters for an analyst relying on explanations, the research question it leads to, and how far "
    "the project closes it. Gaps the project does not close are listed separately (Section 3) so that they "
    "are not claimed by mistake.",
    "Statements that something has not been done are made \"to our knowledge from the sources reviewed\". "
    "They come from a structured search, not a systematic review, and should be read with that caveat.",
]

SUMMARY_HEADER = ["#", "Research gap", "Closest existing work", "Research question", "Status in project"]
SUMMARY = [
    ["G1", "Explanation-robustness tests for IDS use perturbed flows that violate feature dependencies",
     "AL-Essa et al. 2026; Tolay 2026; Gopa & Shalini 2026", "RQ1", "Addressed"],
    ["G2", "Only the label is held fixed; the scale of confidence tolerances and its link to the explanation "
     "are unexamined", "AL-Essa et al. 2026; Tolay 2026", "RQ2", "Addressed"],
    ["G3", "No worst-case (explanation-directed) attack on tabular NIDS that keeps label, confidence and "
     "feasibility", "Dombrowski et al. 2019; Zhang et al. 2020; AL-Essa et al. 2026 (future work)", "RQ3",
     "Addressed (small budget)"],
    ["G4", "Explainer noise floor not separated from perturbation effect", "Visani et al. 2022; AL-Essa et al. 2026",
     "RQ4", "Addressed"],
    ["G5", "Robustness of surrogate and counterfactual explanations for IDS not measured",
     "Slack et al. 2021; Mothilal et al. 2020; AL-Essa et al. 2026 (future work)", "RQ5", "Addressed"],
    ["G6", "Stability reported as global averages; no account of which features and traffic classes drive "
     "instability", "Gopa & Shalini 2026; Bouke et al. 2026; Warnecke et al. 2020", "RQ6", "Addressed"],
    ["G7", "Weak evaluation design: leakage-prone splits, dataset errors, no record-level uncertainty or "
     "matched comparisons", "Arp et al. 2022; Engelen et al. 2021; Lanvin et al. 2023", "RQ7", "Partly"],
    ["G8", "No human-centred evidence on whether explanation drift misleads analysts",
     "Neupane et al. 2022; Gopa & Shalini 2026 (future work)", "–", "Open"],
    ["G9", "Findings not shown across detectors, explainers and datasets",
     "AL-Essa et al. 2026; Tolay 2026", "–", "Open (partly)"],
]

GAPS = [
    {
        "title": "G1. Feasibility of perturbed flows in explanation-robustness tests",
        "State of research":
            "Explanation-robustness studies for IDS perturb inputs without regard to how flow features are "
            "computed. AL-Essa et al. (2026) apply FGSM and PGD to min–max-scaled features bounded only by "
            "an ℓ∞ budget and the [0, 1] range, and say so explicitly. Tolay (2026) adds independent Gaussian "
            "noise to nine traffic statistics, with clipping and non-negativity as the only constraints. Gopa "
            "and Shalini (2026) perturb all NSL-KDD features with ε = 0.2. Separately, adversarial-NIDS "
            "research has established that realistic attacks must respect domain constraints and that "
            "ignoring them changes conclusions (Pierazzi et al., 2020; Apruzzese et al., 2022; Chernikova & "
            "Oprea, 2022; Simonetto et al., 2022; Sheatsley et al., 2022; Grini et al., 2025). That work, "
            "however, measures attack success, not explanation stability.",
        "Gap":
            "To our knowledge, no study measures explanation robustness for flow-based IDS with perturbations "
            "that keep derived features (rates, means, extremes) consistent with the quantities they are "
            "computed from. AL-Essa et al. list exactly this as future work.",
        "Why it matters":
            "CICFlowMeter features are arithmetically coupled: Flow Bytes/s is bytes ÷ duration, a mean is "
            "bounded by its min and max, and so on. A single-feature perturbation creates a flow no flow meter "
            "could emit. A robustness score measured on such inputs describes behaviour the detector never "
            "meets in operation, and it may be too optimistic or too pessimistic.",
        "Research question":
            "RQ1. Does replacing single-feature perturbation with dependency-consistent perturbation change "
            "measured SHAP explanation robustness, and by how much once the size of the input change is "
            "controlled for?",
        "How the project addresses it":
            "31 CICFlowMeter rules, each validated on 1.53 M flows, plus a coupled perturbation that changes a "
            "root quantity and recomputes every derived feature. The same candidate values are compared under "
            "both protocols on matched (record, feature) cells. Result: dependency-consistent perturbation "
            "lowers similarity in every seed (ERS −0.024 on Tuesday, −0.066 on Wednesday). About two thirds of "
            "the Tuesday effect remains after size adjustment.",
    },
    {
        "title": "G2. What \"the same prediction\" means: label, confidence and tolerance scale",
        "State of research":
            "Robustness protocols keep perturbations whose predicted label is unchanged (Ghorbani et al., 2019) "
            "or partition results by whether the label flipped (AL-Essa et al., 2026). Tolay (2026) adds a "
            "single probability tolerance (|Δp| ≤ 0.05). AL-Essa et al. define the worst-case adversary as one "
            "who preserves \"the predicted label and its confidence\", but they do not measure confidence "
            "preservation.",
        "Gap":
            "No study compares confidence tolerances on different scales (probability vs log-odds), reports "
            "how much data each tolerance excludes, or examines how a confidence filter interacts with the "
            "explanation being measured.",
        "Why it matters":
            "Tree-ensemble detectors give saturated probabilities, so a probability tolerance may exclude "
            "almost nothing. TreeSHAP attributions sum to the log-odds (Lundberg et al., 2020), so a log-odds "
            "filter partly selects perturbations with small explanation change. A robustness gain from such a "
            "filter can then be produced by the filter itself, partly by construction.",
        "Research question":
            "RQ2. How do probability and log-odds confidence tolerances change measured robustness and the "
            "share of the data the measurement can describe?",
        "How the project addresses it":
            "Tolerance profiles on both scales (|ΔP| ≤ 0.01/0.02/0.05; |Δlog-odds| ≤ 0.1/0.25/0.5), with "
            "coverage reported next to each robustness value. Result: probability tolerances change ERS by at "
            "most 0.002. At t = 0.1, log-odds tolerances raise similarity but leave only 60–88 % of cells "
            "describable. |Δlog-odds| and the L1 explanation change correlate at Spearman 0.81, which confirms "
            "the partial circularity.",
    },
    {
        "title": "G3. Worst-case explanation manipulation on tabular NIDS",
        "State of research":
            "Explanations can be changed deliberately while the prediction stays the same: Ghorbani et al. "
            "(2019), Dombrowski et al. (2019) and Zhang et al. (2020) show this for neural networks on images, "
            "and Slack et al. (2020) for models built to deceive LIME and SHAP. In IDS, the attacks studied "
            "optimise the classifier loss, and explanation drift is measured as a side effect (AL-Essa et al., "
            "2026). Gopa and Shalini (2026) apply gradient attacks to a Random Forest, which has no input "
            "gradient, without saying how the gradient was obtained.",
        "Gap":
            "No study searches directly for perturbations that maximise explanation change on network-flow "
            "data while keeping the label, the confidence and flow feasibility. AL-Essa et al. name this as "
            "their first future-work item. Gradient-based explanation attacks also do not transfer to tree "
            "detectors.",
        "Why it matters":
            "Measuring incidental drift understates the risk. An analyst who sees an unchanged alert has no "
            "reason to doubt its explanation, so an attacker who can rewrite the explanation without changing "
            "the alert can steer the investigation.",
        "Research question":
            "RQ3. How much more can an explanation-directed adversary change SHAP explanations than random "
            "perturbation, under label, confidence and dependency constraints?",
        "How the project addresses it":
            "A black-box greedy search (works on tree models) over attacker-controllable features, compared "
            "with a random walk of the same query budget, unconstrained and dependency-consistent. Result: "
            "guided search lowers ERS by 0.11–0.20 more than the random walk in every seed. A log-odds "
            "constraint of 0.1 removes about two thirds of that effect. Unconstrained attack results break flow "
            "arithmetic in 99–100 % of runs. Limitation: 96 queries per run, so this is a lower bound on what "
            "a stronger adversary could do.",
    },
    {
        "title": "G4. Separating explainer noise from perturbation effect",
        "State of research":
            "Sampling explainers give different explanations on repeated runs with the same input (Visani et "
            "al., 2022 for LIME). AL-Essa et al. (2026) use KernelSHAP and acknowledge that part of their SHAP "
            "drift may be estimator variance, but leave it unquantified. Most IDS studies report drift without "
            "any repeatability baseline.",
        "Gap":
            "Explanation-robustness results for IDS are rarely reported next to the explainer's own noise "
            "floor, so drift caused by the input cannot be told apart from drift caused by the explainer.",
        "Why it matters":
            "If the noise floor is as large as the measured drift, a study can find instability that the model "
            "does not have, or miss real instability hidden in the noise.",
        "Research question":
            "RQ4. How much of the observed explanation change is explainer estimation noise?",
        "How the project addresses it":
            "Repeatability tests for exact TreeSHAP (repeat, batch, float32, rebuilt explainer). LIME's noise "
            "floor is measured per record. Result: TreeSHAP's floor is exactly 0. LIME's is ERS 0.71–0.74, the "
            "same level as after a perturbation, so LIME drift is only measurable when both explanations use "
            "the same seed.",
    },
    {
        "title": "G5. Robustness of explanation types beyond feature attribution",
        "State of research":
            "IDS robustness studies cover attribution methods: SHAP, LIME, Integrated Gradients and DALEX "
            "(Hermosilla et al., 2025; Munilla & Khammas, 2026; AL-Essa et al., 2026). Counterfactual "
            "explanations (Wachter et al., 2018; Mothilal et al., 2020) are known to be manipulable in other "
            "domains (Slack et al., 2021). AL-Essa et al. name surrogate and counterfactual explanations as "
            "future work.",
        "Gap":
            "No study compares attribution, surrogate and counterfactual explanations of an IDS on the same "
            "perturbations, so it is unknown whether a robustness finding is specific to one explanation type.",
        "Why it matters":
            "Analysts use counterfactual reasoning (\"what would make this flow benign?\") for triage. The same "
            "information can also guide evasion, so its stability matters for both defence and attack.",
        "Research question":
            "RQ5. Does dependency-consistent perturbation affect surrogate (LIME) and counterfactual "
            "explanations in the same way as SHAP?",
        "How the project addresses it":
            "LIME and a greedy counterfactual are evaluated on the same prediction-preserving pairs as SHAP. "
            "Result: the effect has the same direction for all three in every seed. Counterfactual feature-set "
            "Jaccard drops by 0.056 (Tuesday) and 0.125 (Wednesday), the largest drop of the three on "
            "Wednesday.",
    },
    {
        "title": "G6. Per-alert stability and where instability comes from",
        "State of research":
            "Gopa and Shalini (2026) measure stability as the change in global mean |SHAP|. Bouke et al. "
            "(2026) compare global rankings across cross-validation folds. AL-Essa et al. (2026) report "
            "per-sample metrics, but aggregated per dataset. Warnecke et al. (2020) list stability as a "
            "criterion for security explanations without breaking it down by feature type.",
        "Gap":
            "No study reports which feature groups (size, rate, count, timing, window, port) and which traffic "
            "classes drive explanation instability under feasible perturbation.",
        "Why it matters":
            "Global averages can stay constant while individual alerts' explanations change, because opposite "
            "changes cancel. A defender needs to know which explanations to trust for which kinds of traffic.",
        "Research question":
            "RQ6. Which feature groups and traffic classes drive differences in explanation robustness?",
        "How the project addresses it":
            "Per-record ERS, cosine and top-5 overlap, broken down by perturbed-feature group and class. "
            "Result: size and rate features show the largest drops. The attack classes are affected more than "
            "BENIGN, and the slow-rate DoS classes most of all (ERS 0.955 → 0.87). Window and port features "
            "act as built-in controls: they have no dependents and are identical under both protocols.",
    },
    {
        "title": "G7. Rigour of the evaluation itself",
        "State of research":
            "Pitfalls such as sampling bias and data snooping are common in ML-for-security papers (Arp et al., "
            "2022). CICIDS2017 contains extraction and labelling errors (Engelen et al., 2021; Lanvin et al., "
            "2023). Benchmark redundancy has distorted IDS evaluation since KDD Cup 99 (Tavallaee et al., "
            "2009). Explanation studies typically report one trained model, means ± SD over samples, and "
            "unmatched comparisons between conditions. Tolay (2026) is an exception that bootstraps over base "
            "records.",
        "Gap":
            "Explanation-robustness comparisons for IDS rarely combine matched comparisons between conditions, "
            "record-level uncertainty, independent full-pipeline replications, coverage reporting and a check "
            "for near-duplicate leakage.",
        "Why it matters":
            "Without matched cells, a condition can look more robust only because it describes different "
            "records. Without replication, a result can be an artefact of one split. With leakage, "
            "detection looks easy and the records studied are unrepresentative.",
        "Research question":
            "RQ7. Do the findings hold across pipeline seeds, under a temporal split, and on a second capture "
            "day with different attacks?",
        "How the project addresses it":
            "Record-level cluster bootstrap, matched cells, change-size standardisation, 5 seeds (Tuesday), a "
            "blocked temporal split, a second day (Wednesday, 5 DoS classes) and a nearest-neighbour leakage "
            "check. Every main effect keeps its sign across all of these. Partly closed: the leakage check "
            "shows CICIDS2017 brute-force flows are near-duplicates under any split, which limits what the "
            "detector itself demonstrates.",
    },
]

OPEN = [
    "**G8. Human-centred evaluation.** Surveys ask for explanations evaluated with their users (Neupane et al., "
    "2022), and Gopa and Shalini (2026) list an analyst study as future work. Nothing is known about whether "
    "analysts notice drifted explanations or change their decisions because of them. The project's metrics "
    "measure how much an explanation changes, not how much that matters to a person. A user study needs "
    "participants and ethics approval and is outside the project's scope.",
    "**G9. Generality across detectors, explainers and datasets.** The project uses one tree detector "
    "(XGBoost), CICFlowMeter features and two CICIDS2017 days. AL-Essa et al. (2026) cover a neural detector "
    "but without feasibility constraints. Applying the dependency-consistent protocol to neural detectors with "
    "gradient explanations, and to other datasets and feature extractors (UNSW-NB15, CICIoT2023, corrected "
    "CICIDS2017 re-extractions), remains open. Each new feature extractor needs its own rules.",
    "**Defences for explanations.** Whether adversarial training or explanation regularisation stabilises "
    "explanations under feasible, explanation-directed attacks is untested. The one IDS claim we found (Gopa & "
    "Shalini, 2026) rests on a global stability measure.",
]

TRACE_HEADER = ["Gap", "Research question", "Objective", "Main evidence (files)"]
TRACE = [
    ["G1", "RQ1", "Build validated flow rules and a coupled perturbation; compare matched cells with size control",
     "src/network_constraints.py, src/coupled_perturbation.py; reports/phase7, reports/paper_tables"],
    ["G2", "RQ2", "Profile probability and log-odds tolerances with coverage; test circularity",
     "src/confidence_validator.py; reports/phase9_margin_checks.json"],
    ["G3", "RQ3", "Black-box explanation-directed search vs random walk under label, confidence and rule constraints",
     "src/explanation_attack.py; reports/gaps/summary (G1, G2)"],
    ["G4", "RQ4", "Measure explainer repeatability (TreeSHAP, LIME)", "src/shap_repeatability.py; reports/gaps/summary (G3)"],
    ["G5", "RQ5", "Compare SHAP, LIME and counterfactuals on identical perturbations",
     "src/alt_explainers.py; reports/gaps/summary (G3)"],
    ["G6", "RQ6", "Break robustness down by feature group and class", "src/attack_analysis.py; reports/paper_tables"],
    ["G7", "RQ7", "Replicate across seeds, temporal split and a second day; check leakage",
     "experiments/check_leakage.py; reports/phase8"],
]

CITED = ["AL-Essa", "Apruzzese", "Arp", "Bouke", "Chernikova", "Dombrowski", "Engelen", "Ghorbani", "Gopa",
         "Grini", "Hermosilla", "Lanvin", "Lundberg, S. M., Erion", "Mothilal", "Munilla", "Neupane", "Pierazzi",
         "Sheatsley", "Simonetto", "Slack, D., Hilgard, S., Jia", "Slack, D., Hilgard, S., Lakkaraju",
         "Tavallaee", "Tolay", "Visani", "Wachter", "Warnecke", "Zhang"]


def build():
    doc = styled_document()
    doc.add_paragraph(TITLE, style="Title")
    para(doc, SUBTITLE, size=10, color=MUTED, space_after=12)

    doc.add_heading("1. Purpose and overview", level=1)
    for t in INTRO:
        para(doc, t)
    caption(doc, "Table 1. Research gaps, the closest existing work, and their status in this project.")
    table(doc, SUMMARY_HEADER, SUMMARY, [0.9, 6.0, 4.6, 1.6, 3.5], font=8.5, status_col=4)

    doc.add_heading("2. Gaps addressed by the project", level=1)
    for g in GAPS:
        doc.add_heading(g["title"], level=2)
        for label in ("State of research", "Gap", "Why it matters", "Research question", "How the project addresses it"):
            p = doc.add_paragraph()
            add_runs(p, f"**{label}.** ")
            add_runs(p, g[label])
            p.paragraph_format.space_after = Pt5
    doc.add_heading("3. Gaps that remain open", level=1)
    for t in OPEN:
        bullet(doc, t)

    doc.add_heading("4. From gaps to objectives", level=1)
    para(doc, "Each addressed gap maps to one research question and one objective. The last column points to "
              "the code and outputs that provide the evidence.")
    caption(doc, "Table 2. Traceability from research gap to question, objective and evidence.")
    table(doc, TRACE_HEADER, TRACE, [1.2, 1.8, 7.0, 6.6], font=8.5)

    doc.add_heading("5. Summary statement", level=1)
    para(doc, "Existing studies show that IDS explanations can drift under adversarial perturbation. They "
              "measure that drift with perturbations that violate how flow features are computed, with the "
              "label as the only invariant, without an explainer noise floor, for attribution methods only, "
              "and mostly as incidental side effects of attacks on the classifier. This project measures "
              "explanation robustness for a flow-based detector under dependency-consistent, "
              "confidence-controlled perturbations. It adds an explanation-directed adversary and two other "
              "explanation types, and evaluates all of this with matched, replicated, record-level statistics. "
              "Human-centred evaluation and generality beyond one detector and dataset remain open.")

    doc.add_heading("References", level=1)
    refs = [r for r in REFS if any(r.lstrip("† ").startswith(c) for c in CITED)]
    for r in refs:
        p = para(doc, r, size=9.5, space_after=3)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
    doc.save(OUT)
    print("written", OUT, f"({len(refs)} references)")


from docx.shared import Pt  # noqa: E402
Pt5 = Pt(5)

if __name__ == "__main__":
    build()
