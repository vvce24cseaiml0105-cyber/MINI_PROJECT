"""
Build two documents from the 2025-2026 literature (searched 2026-11-29):

    docs/Recent_Literature_Survey_2025_2026.docx / .pdf
    docs/Open_Gaps_and_Proposed_Publications.docx / .pdf

Reading level of each source is marked: [R] full text (or its main sections) read;
[A] abstract, listing or search excerpt only. Numbers are quoted only from text read verbatim.

Usage:
    python -m experiments.make_recent_docs
"""

import sys
from pathlib import Path

from docx.shared import Cm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.make_gap_report import add_runs, para, bullet, table, caption, MUTED  # noqa: E402
from experiments.make_literature_survey import styled_document  # noqa: E402
from experiments.docx_to_pdf import convert  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATE = "29 November 2026"


def render(doc, blocks):
    """blocks: ("h1"|"h2", text) | ("p", text) | ("b", [texts]) | ("t", caption, header, rows, widths) | ("lab", {label: text})"""
    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2"):
            doc.add_heading(b[1], level=1 if kind == "h1" else 2)
        elif kind == "p":
            para(doc, b[1])
        elif kind == "b":
            for t in b[1]:
                bullet(doc, t)
        elif kind == "t":
            caption(doc, b[1])
            table(doc, b[2], b[3], b[4], font=8.5)
        elif kind == "lab":
            for label, text in b[1].items():
                p = doc.add_paragraph()
                add_runs(p, f"**{label}.** ")
                add_runs(p, text)
                p.paragraph_format.space_after = Pt(5)


def refs(doc, items):
    doc.add_heading("References", level=1)
    para(doc, "[R] = full text or its main sections read; [A] = abstract, listing or search excerpt only. "
              "[A] entries are described only at that level; check them before citing in a submission.",
         size=9, color=MUTED)
    for r in items:
        p = para(doc, r, size=9.5, space_after=3)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)


# ============================================================================ references
REFS = {
    "elmahmoud": "[R] El-Mahmoud, E., Orojo, A. K., Rivas, P., & Leal, E. (2026). Protocol-aware auditing of domain-blind feature attribution in network intrusion detection. LatinX in AI Workshop at NeurIPS 2026 (poster). arXiv:2611.16018.",
    "rajhans": "[R] Rajhans, M., & Khawarey, V. (2026). Beyond gradient-based attacks: Adversarial robustness and explainability stability in cybersecurity classifiers. arXiv:2607.01679 (extends their ICAART 2026 paper).",
    "mia": "[R] Mia, M., & Pritom, M. M. A. (2025). Explainable but vulnerable: Adversarial attacks on XAI explanation in cybersecurity applications. IEEE TPS 2025. arXiv:2510.03623.",
    "caraker": "[R] Caraker, D., Arnold, B., & Rhoads, D. (2026). First-mover bias in gradient boosting explanations: Mechanism, detection, and resolution. arXiv:2603.22346 (under revision for TMLR).",
    "alessa": "[R] AL-Essa, M., Atoum, M., Imran, M., ALi, W. A., Alassaf, N., & Alsaadi, M. S. (2026). Evaluating the robustness of explainable AI methods to adversarial attacks in intrusion and malware detection. Discover Artificial Intelligence, 6, 1811.",
    "gopa": "[R] Gopa, P., & Shalini, T. G. (2026). Adversarial robustness and explainability in intrusion detection systems: Maintaining XAI integrity under adversarial attacks. ICADS 2026. doi:10.1109/ICADS69450.2026.11545463.",
    "tolay": "[R] Tolay, A. (2026). Beyond detection accuracy: Measuring explanation cost, stability, and utility for resource-aware IoT intrusion detection. arXiv:2608.10349.",
    "munilla": "[A] Munilla, J., & Khammas, R. M. (2026). Evaluation of explainable AI in IoT intrusion detection systems under DeepFool adversarial conditions. Sensors, 26(10), 2924.",
    "bouke": "[A] Bouke, M. A., et al. (2026). Multi-level distributional entropy from flow summary statistics for explainable network intrusion detection. arXiv:2606.29797.",
    "hermosilla": "[A] Hermosilla, P., Berríos, S., & Allende-Cid, H. (2025). Explainable AI for forensic analysis: A comparative study of SHAP and LIME in intrusion detection models. Applied Sciences, 15(13), 7329.",
    "grini": "[A] Grini, A., Taheri, O., El Khamlichi, B., & El Fallah-Seghrouchni, A. (2025). Constrained network adversarial attacks: Validity, robustness, and transferability. arXiv:2505.01328.",
    "ijis_detect": "[A] Detecting adversarial evasion in deep learning intrusion detection systems using explainable AI (2026). International Journal of Information Security. doi:10.1007/s10207-026-01299-x.",
    "ijis_transfer": "[A] Estimating adversarial transferability from feature-importance similarity in explainable intrusion detection systems (2026). International Journal of Information Security. doi:10.1007/s10207-026-01333-y.",
    "icpads": "[A] Revealing the vulnerabilities of learning-based network intrusion detectors through XAI-guided adversarial attack (2025). IEEE ICPADS 2025.",
    "mdpi_review": "[A] Explainable AI-based intrusion detection systems for Industry 5.0 and adversarial XAI: A systematic review (2025). Information (MDPI), 16(12), 1036.",
    "frontiers": "[A] Beyond black-box detection: A survey of explainable artificial intelligence for trustworthy intrusion detection across classical and quantum paradigms (2026). Frontiers in Artificial Intelligence. doi:10.3389/frai.2026.1929727.",
    "cloud_rw": "[A] Explainable robust cloud intrusion detection against adversarial evasion using SHAP-guided feature reweighting (2026). Venue to be confirmed.",
    "interval": "[A] Interval-valued SHAP in tree-based models (2026). arXiv:2610.11953 (listed as ICDM 2026).",
    "ensembleshap": "[A] EnsembleSHAP: Faithful and certifiably robust attribution for random subspace method (2026). arXiv:2603.30034.",
    "roshap": "[A] RoSHAP: A distributional framework and robust metric for stable feature attribution (2026). arXiv:2605.15154.",
    "shapreg": "[A] SHAP-guided regularization in machine learning models (2025). arXiv:2507.23665.",
    "selfexpl": "[A] A self-explainable deep architecture for security applications (2026). arXiv:2608.05552.",
    "drl_uap": "[A] Probabilistic robustness-driven universal adversarial perturbations with explainability against deep reinforcement learning-based intrusion detection system (2026). arXiv:2609.30605.",
    "crossds": "[A] On the cross-dataset generalization of machine learning for network intrusion detection (2024). arXiv:2402.10974 (corrected LycoS-IDS2017 data).",
    "iiot": "[A] Cross-domain generalization failure in lightweight intrusion detection models for IIoT networks (2026). arXiv:2607.00553.",
    "netflow": "[A] Deep learning for contextualized NetFlow-based network intrusion detection: Methods, data, evaluation and deployment (2026). arXiv:2602.05594.",
    "problemspace": "[A] Towards realistic problem-space adversarial attacks against machine learning in network intrusion detection (2024). ACM. doi:10.1145/3664476.3669974.",
}


# ============================================================================ document 1: survey
SURVEY = [
    ("h1", "1. Purpose and scope"),
    ("p", "This survey updates the project's literature review with work published or posted in 2025–2026. "
          "It focuses on the project's subject: the robustness of explanations of machine-learning network "
          "intrusion detectors under realistic input changes and attacks. Earlier foundations (SHAP, LIME, "
          "Slack et al. 2020, constrained adversarial examples) are covered in docs/Literature_Survey.docx and "
          "are not repeated."),
    ("p", "**Method.** Web searches on 29 November 2026 (extended mode) on six themes: explanation "
          "robustness in IDS, attacks on explanations, LLM explanations for alerts, constrained adversarial "
          "attacks on NIDS, robust SHAP for tree ensembles, and dataset and generalisation flaws. Four papers "
          "closest to the project were read in full or in their main sections ([R]). The rest are described "
          "from abstracts or listings ([A]) and only at that level. Numbers are quoted only from text read "
          "verbatim."),
    ("h1", "2. Thematic review"),
    ("h2", "2.1 Explanation robustness in intrusion detection"),
    ("p", "Studies of whether IDS explanations stay stable under attack multiplied in 2026:"),
    ("b", [
        "**AL-Essa et al. (2026)** [R] measure SHAP, Integrated Gradients and DALEX drift under FGSM/PGD on "
        "CICIDS2017 and CICMalMem22. They separate label-preserved from label-flipped inputs and find "
        "measurable, method-dependent drift even when the label is kept. Their future work asks for "
        "explanation-directed attacks, domain constraints and other explanation paradigms.",
        "**Rajhans & Khawarey (2026)** [R] go beyond gradient attacks for tree ensembles. They attack Random "
        "Forest and XGBoost with black-box ZOO, Square Attack and HopSkipJump on phishing, UNSW-NB15, "
        "NF-ToN-IoT and HIKARI-2021, and define a robustness index (RI) and an explanation-stability index "
        "(ESI) over a range of budgets. Two findings stand out. ZOO gives \"degenerate results against XGBoost "
        "(apparent RI ~0.98)\" while Square Attack gives about 0.36 on the same model, so the choice of attack "
        "decides the conclusion. And XGBoost's ESI (about 0.06–0.16) is lower than Random Forest's "
        "(0.14–0.29). Perturbations are unconstrained ℓ∞ on z-scored features. All values are single-run "
        "point estimates. Labels and confidence are not held fixed when explanations are compared.",
        "**Tolay (2026)** [R] measures TreeSHAP stability under prediction-preserving Gaussian noise on "
        "CICIoT2023 with a single |Δp| ≤ 0.05 tolerance and a record bootstrap.",
        "**Munilla & Khammas (2026)** [A] compare SHAP and LIME under DeepFool on IoT IDS data. They report "
        "that SHAP changes less than LIME, while LIME keeps its ranks more stable, which they call a trade-off.",
        "**Gopa & Shalini (2026)** [R] claim that adversarial training preserves SHAP stability for a Random "
        "Forest on NSL-KDD, based on a global mean-|SHAP| measure.",
        "**Defensive use.** A 2026 International Journal of Information Security article [A] uses SHAP "
        "instability as a secondary signal for detecting adversarial evasion in LSTM/GRU detectors. A second "
        "article in the same journal [A] estimates adversarial transferability between models from the "
        "similarity of their feature importances.",
    ]),
    ("h2", "2.2 Explainer validity: domain-blind queries"),
    ("p", "**El-Mahmoud et al. (2026)** [R] (NeurIPS 2026 LXAI workshop, posted 11 November 2026) is the work "
          "closest to this project. They define \"domain blindness\": explainers query the model at states "
          "that break domain rules, for example LIME neighbourhoods, SHAP coalitions, and IG or DeepLIFT "
          "baselines. They formalise a rule-valid set built from domain, order, protocol-gate and derived-feature "
          "rules, and prove \"valid-query invariance\": models that agree inside the valid set receive the same "
          "attribution from a procedure confined to it. Their protocol-aware variants (PA-LIME, PA-SHAP, PA-IG, "
          "PA-DeepLIFT) repair or condition the explainer's queries. Evaluation covers NSL-KDD, CIC-IDS-2017, "
          "UNSW-NB15 and CSE-CIC-IDS2018 with DNN, Random Forest and XGBoost detectors. The approach "
          "changes the conclusions: for example, in six settings where standard LIME has perfect top-feature "
          "repeatability, PA-LIME's mean is 0.575. The rules act in the encoded tabular space. The authors "
          "describe empirical-support consistency and raw-event reconstructability as \"progressively stronger "
          "validation layers\" and leave both untested."),
    ("p", "**Relation to this project.** The two works are complementary. El-Mahmoud et al. constrain where "
          "the explainer queries the model. This project constrains the input being explained, using 31 "
          "CICFlowMeter rules validated on 1.53 M raw flows and a coupled perturbation that recomputes derived "
          "features in raw units. It then measures how SHAP, LIME and counterfactual explanations change. "
          "Neither work tests whether a perturbed flow can be reproduced from real packets. Because their paper "
          "is concurrent, the project's manuscript must cite it and narrow its novelty claim to input-side, "
          "raw-unit dependency consistency and the robustness measurements built on it."),
    ("h2", "2.3 Attacks on explanations in security applications"),
    ("p", "**Mia & Pritom (2025)** [R] (IEEE TPS 2025) reproduce six explanation attacks on phishing, malware, "
          "intrusion and fraudulent-website detection with LR, XGBoost and MLP models:"),
    ("b", [
        "output shuffling;",
        "scaffolding against out-of-distribution probes (Slack et al.);",
        "data poisoning toward a target explanation;",
        "a black-box manifold attack;",
        "Makrut fine-tuning against LIME;",
        "biased sampling of the SHAP background.",
    ]),
    ("p", "The fairwashing attacks, which hide a feature's importance, were highly effective. The two "
          "attacks that perturb inputs to manipulate explanations were weak. Data poisoning was "
          "\"hardly effective\" (Spearman 0.92–1.0). The black-box attack succeeded on 8 % of samples for one "
          "dataset and 0 % elsewhere, and produced unrealistic feature values. Defences exist for only two of "
          "the six attacks. The intrusion dataset used is a small Kaggle set, not a flow benchmark. An ICPADS "
          "2025 paper [A] uses SHAP and LIME rankings to choose which traffic features to perturb for evasion. "
          "A 2025 systematic review on adversarial XAI for Industry 5.0 IDS [A] lists explanation "
          "randomisation, input validation and ensemble explanations as candidate defences."),
    ("h2", "2.4 Stability of SHAP for tree ensembles"),
    ("p", "**Caraker et al. (2026)** [R] identify \"first-mover bias\" in gradient boosting: \"each tree fits the "
          "residuals of all previous trees\". Whichever feature of a correlated group is chosen first therefore "
          "gains a self-reinforcing share of the SHAP importance, which they call an \"artifact of optimization "
          "path dependence, not a property of the data\". Their remedy, DASH, averages TreeSHAP over a diverse "
          "set of near-optimal XGBoost models. It raises ranking stability on Breast Cancer \"from 0.376 to "
          "0.925\" and moves the variance of the explanation from model-dominated (40.6 %) to data-dominated "
          "(73.6 %). They also propose diagnostics that work without ground truth. This is directly relevant "
          "here: CICFlowMeter features form tightly correlated groups (durations, IAT totals, byte and packet "
          "counts, rates), and the project's detector is XGBoost."),
    ("p", "Other 2025–2026 work proposes robust SHAP variants [A]:"),
    ("b", [
        "interval-valued SHAP for trees, which captures how attributions shift under small changes to the "
        "training data (listed for ICDM 2026);",
        "EnsembleSHAP, which claims provable robustness for random-subspace ensembles;",
        "RoSHAP, a distributional stability metric;",
        "SHAP-guided regularisation, which adds a stability penalty during training.",
    ]),
    ("p", "None of these is evaluated on network flows with domain-valid perturbations."),
    ("h2", "2.5 Feasible adversarial perturbation of network traffic"),
    ("p", "Constraint-aware attacks continue to develop. Grini et al. (2025) [A] model numerical and categorical "
          "dependencies and treat protocol validity as a hard requirement. A 2024 ACM paper [A] studies "
          "realistic problem-space attacks against NIDS, and related work manipulates real traffic with packet "
          "tools. The field agrees on a two-step check: feature-space validity, then realisability as "
          "traffic. Explanation-robustness studies, including this project's to date, stop at the first step."),
    ("h2", "2.6 Data, generalisation and evaluation"),
    ("p", "Corrected re-extractions of CIC-IDS2017 continue to appear (e.g. LycoS-IDS2017, arXiv:2402.10974 [A]), "
          "with cross-dataset MCC often near zero. A 2026 IIoT study [A] reports that cross-domain failure is a "
          "recurring property of lightweight NIDS. A 2026 NetFlow survey [A] repeats the labelling and temporal "
          "separation problems of CIC-IDS2017 and CSE-CIC-IDS2018. A 2026 Frontiers survey of explainable "
          "IDS [A] argues that neither a detection score nor an attribution plot is evidence of explanation "
          "quality. It asks for faithfulness, stability and sparsity to be measured, and for analyst outcomes "
          "(decision accuracy, time-to-triage) to be compared with and without explanations."),
    ("h2", "2.7 LLM and self-explaining approaches"),
    ("p", "LLM-based alert triage and LLM-written explanations of IDS decisions are emerging [A]. The surveys "
          "warn that a plausible explanation need not be faithful, and we found no benchmark of the "
          "faithfulness or robustness of LLM explanations for flow alerts. Mia & Pritom (2025) list "
          "manipulation of LLM explanations as future work. Self-explaining deep architectures for security "
          "(arXiv:2608.05552 [A]) offer an alternative to post-hoc explainers whose robustness has not been "
          "compared under feasible perturbations."),
    ("h1", "3. Comparison of the closest recent studies"),
    ("t", "Table 1. Closest 2025–2026 studies and this project. [A] rows rely on abstracts or listings.",
     ["Study", "Data", "Detector / explainer", "Perturbation", "Validity enforced", "Invariant", "Stats"],
     [["Mia & Pritom 2025 [R]", "Phishing, small IDS set, malware, e-shop", "LR, XGB, MLP / SHAP, LIME, IG",
       "6 explanation attacks", "None (unrealistic values noted)", "Label (some attacks)", "Single examples"],
      ["AL-Essa et al. 2026 [R]", "CICIDS2017, CICMalMem22", "DNN / KernelSHAP, IG, DALEX", "FGSM, PGD",
       "[0, 1] range", "Label kept vs flipped", "Mean ± SD"],
      ["Rajhans & Khawarey 2026 [R]", "Phishing, UNSW-NB15, NF-ToN-IoT, HIKARI", "MLP, RF, XGB / TreeSHAP, KernelSHAP",
       "FGSM, PGD, ZOO, Square, HSJ", "None", "None", "Single run"],
      ["Tolay 2026 [R]", "CICIoT2023", "DT, RF, XGB / TreeSHAP", "Gaussian noise", "Clipping",
       "Label + |Δp| ≤ 0.05", "Record bootstrap"],
      ["El-Mahmoud et al. 2026 [R]", "NSL-KDD, CIC-IDS-2017, UNSW-NB15, CSE-CIC-IDS2018", "DNN, RF, XGB / LIME, SHAP, IG, DeepLIFT (+PA)",
       "FGSM, PGD + repair; explainer queries", "Rule-valid set (encoded space)", "–", "Not reported (S)"],
      ["Munilla & Khammas 2026 [A]", "IoT IDS", "– / SHAP, LIME", "DeepFool", "–", "–", "–"],
      ["This project", "CICIDS2017 Tue, Wed", "XGB / TreeSHAP, LIME, counterfactual",
       "Observed values; coupled; explanation-directed search", "31 raw-unit CICFlowMeter rules + recomputation",
       "Label; |ΔP|, |Δlog-odds| profiles", "Record bootstrap, 2–5 pipeline seeds"]],
     [2.6, 2.5, 2.6, 2.4, 2.4, 2.1, 2.0]),
    ("p", "(S) = taken from a summary of the unread part of the paper."),
    ("h1", "4. What the recent literature changes for this project"),
    ("b", [
        "**Novelty must be re-stated.** Rule-validity for NIDS explanations is now an active topic "
        "(El-Mahmoud et al.). The project's distinct claims are: input-side dependency consistency in raw "
        "CICFlowMeter units, validated on raw flows; a matched comparison with single-feature perturbation, "
        "with size control; confidence-tolerance profiles; and an explanation-directed attack under these "
        "constraints.",
        "**A new mechanism to test.** First-mover bias (Caraker et al.) may explain part of why "
        "dependency-consistent perturbation lowers XGBoost SHAP similarity: coupled edits move correlated "
        "feature groups together, and boosting concentrates attribution arbitrarily within such groups.",
        "**Attack choice decides conclusions** (Rajhans & Khawarey). The project's explanation-directed search "
        "should be compared with query-matched black-box baselines.",
        "**Defences of explanations are under-evaluated.** Defended models' explanation stability was not "
        "measured by Rajhans & Khawarey, and defences exist for only two of six attacks in Mia & Pritom.",
        "**Realisability is the next validation layer** for both this project and El-Mahmoud et al.",
    ]),
    ("h1", "5. Conclusion"),
    ("p", "Recent work confirms that IDS explanations drift under attack, that results depend heavily on the "
          "attack and explainer chosen, and that ignoring domain validity, in the inputs or in the explainer's "
          "queries, changes conclusions. What is still missing is evidence that is realisable at the traffic "
          "level, controls for model-induced instability, evaluates defences per alert, and measures effects "
          "on analysts. The companion document (Open Gaps and Proposed Publications) turns these gaps into "
          "concrete studies built on the project's code."),
]
SURVEY_REFS = ["mia", "elmahmoud", "rajhans", "caraker", "alessa", "gopa", "tolay", "munilla", "bouke",
               "hermosilla", "grini", "ijis_detect", "ijis_transfer", "icpads", "mdpi_review", "frontiers",
               "cloud_rw", "interval", "ensembleshap", "roshap", "shapreg", "selfexpl", "drl_uap", "crossds",
               "iiot", "netflow", "problemspace"]


# ============================================================================ document 2: gaps + proposals
GAPS_TABLE = [
    ["N1", "Dependency-consistent perturbations are not shown to be realisable as traffic",
     "El-Mahmoud et al. (raw reconstruction untested); this project's limitation 2; Grini et al.", "P1"],
    ["N2", "Model-induced (first-mover) SHAP instability is not separated from input-induced drift",
     "Caraker et al.; Rajhans & Khawarey (XGB ESI < RF)", "P2"],
    ["N3", "Defences of explanations are not evaluated per alert against explanation-directed attacks",
     "Rajhans & Khawarey (no ESI for defended models); Mia & Pritom (4 of 6 attacks undefended); Gopa & Shalini", "P3"],
    ["N4", "Explanation attacks on flow data use weak or non-query-matched baselines",
     "Rajhans & Khawarey (ZOO degenerate); Mia & Pritom (ME attacks weak); this project (96-query budget)", "P4"],
    ["N5", "Input validity and explainer-query validity have not been studied together",
     "El-Mahmoud et al. (queries only); this project (inputs only)", "P5"],
    ["N6", "Rules and results do not transfer across feature extractors and corrected datasets",
     "LycoS-IDS2017; IIoT cross-domain; NetFlow survey", "P6"],
    ["N7", "Robustness and faithfulness of LLM-written alert explanations are unmeasured",
     "Frontiers survey 2026; Mia & Pritom future work", "P7"],
    ["N8", "No evidence on analysts' decisions under explanation drift",
     "Frontiers survey 2026; Neupane et al.; El-Mahmoud et al. limitation", "P8"],
]

PROPOSALS = [
    {
        "title": "P1. From feature-consistent to traffic-realisable perturbations (addresses N1)",
        "Idea": "Show that the coupled perturbations correspond to packet sequences that CICFlowMeter would "
                "actually turn into the perturbed feature vector, and re-measure explanation robustness on "
                "only the realisable subset.",
        "Method": "For each coupled edit, synthesise a packet train with Scapy that matches the root quantities "
                  "(per-direction packet counts and sizes, inter-arrival times, duration, TCP flags, window). Run "
                  "it through CICFlowMeter (Java 17 is already installed). Compare the extracted feature vector "
                  "with the coupled one feature by feature, and record a realisability rate per feature and per "
                  "class. Repeat the E1-vs-E2 and attack analyses on the realisable subset.",
        "Implementation": "New src/flow_synthesis.py (packet-train generator) and experiments/run_realisability.py; "
                          "reuses coupled_perturbation, network_constraints and robustness_metrics. Tests: a round "
                          "trip on unmodified flows reproduces their features within tolerance.",
        "Expected contribution": "The first explanation-robustness results for NIDS at problem-space validity, "
                                 "which is the layer El-Mahmoud et al. leave open. It also quantifies how many "
                                 "rule-valid flows are not realisable.",
        "Effort / risk": "6–8 weeks. Risk: CICFlowMeter quirks such as timeouts, double counting (rule S15) and "
                         "flag handling. Mitigation: start with the TCP brute-force classes (Tuesday).",
    },
    {
        "title": "P2. Model-induced vs input-induced explanation instability (addresses N2)",
        "Idea": "Test whether part of the drop in SHAP similarity under dependency-consistent perturbation is "
                "first-mover bias in XGBoost rather than a property of the traffic.",
        "Method": "Compare four model families on identical matched cells: (a) a single XGBoost; (b) a "
                  "seed-averaged XGBoost ensemble; (c) a DASH-style diverse ensemble with averaged TreeSHAP; "
                  "(d) Random Forest. Measure the between-model SHAP variance on clean flows (the model noise "
                  "floor) and the E2 − E1 effect for each family. Decompose explanation change into within-group "
                  "redistribution (among correlated CICFlowMeter features) and between-group change. If coupled "
                  "edits mainly redistribute mass within correlated groups, group-level SHAP (summed per "
                  "dependency group) should be much more stable.",
        "Implementation": "New src/ensemble_shap.py (seed-averaged and diverse ensembles, averaged TreeSHAP), a "
                          "feature-group map derived from the 31 rules, and new options for the existing batch "
                          "experiment. Compute is moderate: TreeSHAP is exact, and ensembles of 10–30 models are "
                          "feasible.",
        "Expected contribution": "Separates explainer and model artefacts from input effects in NIDS explanation "
                                 "robustness. Tests a 2026 mechanism on security data. Gives practical guidance: "
                                 "report group-level attributions, or average models.",
        "Effort / risk": "3–4 weeks. Low risk: most infrastructure exists. A null result (no first-mover "
                         "effect) is still publishable as a control.",
    },
    {
        "title": "P3. Defending explanations, evaluated per alert (addresses N3)",
        "Idea": "Evaluate explanation defences against the project's explanation-directed attack using "
                "per-record metrics, instead of the global measures used by Gopa & Shalini.",
        "Method": "Three defence families:",
        "bullets": [
            "**Training-time:** augmentation with coupled perturbations, SHAP-stability regularisation for "
            "boosted trees (via a differentiable surrogate or monotone/interaction constraints), and model "
            "averaging (P2).",
            "**Monitoring:** an explanation-drift detector that flags inputs whose attributions move "
            "abnormally for an unchanged prediction, scored by ROC on attacked vs clean flows.",
            "**Explainer-side:** group-level attributions and multiple-explainer agreement.",
        ],
        "Method (cont.)": "Report clean accuracy, attack success on explanations (guided − random ERS gap), "
                          "monitor ROC-AUC, and coverage.",
        "Implementation": "New src/explanation_defences.py and experiments/run_defences.py. Reuses "
                          "explanation_attack (adding an adaptive-attacker mode that knows the monitor) and "
                          "gap_analysis.",
        "Expected contribution": "The first per-alert evaluation of explanation defences on flow data under a "
                                 "feasible, explanation-directed adversary, including adaptive attacks on the "
                                 "monitor.",
        "Effort / risk": "6–8 weeks. Risk: an adaptive attacker may defeat the monitor. That is still a result "
                         "worth reporting.",
    },
    {
        "title": "P4. Stronger, query-matched explanation attacks on flow detectors (addresses N4)",
        "Idea": "Measure how much explanation drift depends on the attack, at equal query budgets and under "
                "the same validity constraints.",
        "Method": "Compare the greedy search with constraint-aware evolutionary search (a MoEvA2-style "
                  "multi-objective search over drift, label, confidence and validity), Square-style random "
                  "search, and transfer attacks from a surrogate model. Plot drift against queries (budget "
                  "curves from 96 to about 5,000) and report transferability of explanation attacks across "
                  "models. Port the fairwashing attacks of Mia & Pritom (biased background, scaffolding) to "
                  "CICIDS2017 flows to see whether they hold on real flow data.",
        "Implementation": "Extend src/explanation_attack.py with new policies, plus experiments/run_attack_budget.py.",
        "Expected contribution": "Worst-case bounds and attack-dependence curves for NIDS explanations, which "
                                 "answers the \"attack choice decides conclusions\" finding of Rajhans & Khawarey "
                                 "under feasibility constraints.",
        "Effort / risk": "4–6 weeks; compute-heavy (parallel runs as in the gap experiments).",
    },
    {
        "title": "P5. Valid inputs and valid queries together (addresses N5)",
        "Idea": "Cross the project's input-side constraint (single vs coupled perturbation) with explainer-side "
                "query control (standard vs protocol-aware backgrounds and coalitions, after El-Mahmoud et al.).",
        "Method": "A 2 × 2 design per explainer (TreeSHAP with interventional vs rule-valid backgrounds; LIME with "
                  "standard vs rule-repaired sampling). Measure robustness, faithfulness (deletion/insertion) and "
                  "agreement. The question is whether the two kinds of validity interact or add up.",
        "Implementation": "Rule-repair operator built from network_constraints (projection onto the rule-valid "
                          "set), a background-selection utility, and a LIME sampler hook in alt_explainers.",
        "Expected contribution": "Unifies two complementary 2026 lines of work and shows which validity matters "
                                 "more for each explainer.",
        "Effort / risk": "4 weeks. Coordinate with or cite the concurrent authors.",
    },
    {
        "title": "P6. Transfer across extractors and corrected datasets (addresses N6)",
        "Idea": "Test whether the findings hold beyond the original CICIDS2017 CSVs.",
        "Method": "Port the rules to corrected CIC-IDS2017 re-extractions (Engelen et al.; LycoS) and "
                  "CSE-CIC-IDS2018. Learn candidate dependency rules automatically from data (regression and "
                  "inequality mining) and compare them with the hand-written rules. Repeat the E1/E2 comparison "
                  "per dataset, and add a cross-dataset train/test pair.",
        "Implementation": "New src/rule_mining.py; dataset loaders; reuses the full Phase 7/8 pipeline.",
        "Expected contribution": "Generality of the dependency effect, plus a reusable rule-mining procedure for "
                                 "other feature extractors (e.g. NetFlow-based NF-* datasets).",
        "Effort / risk": "5–7 weeks. Risk: corrected datasets change feature definitions.",
    },
    {
        "title": "P7. Robustness of LLM-written alert explanations (addresses N7)",
        "Idea": "Measure whether narrative explanations generated by an LLM from SHAP values and flow features "
                "stay faithful and stable under the same dependency-consistent perturbations.",
        "Method": "Generate explanations for original and perturbed flows. Extract the features each narrative "
                  "cites, and score faithfulness against TreeSHAP (top-k agreement, sign agreement) and stability "
                  "against the original narrative. Include an adversarial setting in which the flow is "
                  "perturbed to change the narrative while the alert stays the same.",
        "Implementation": "New src/llm_explanations.py with a provider-agnostic client, fixed prompts and "
                          "temperature 0, plus a feature-extraction parser; small samples (cost-bounded).",
        "Expected contribution": "First robustness evidence for LLM explanations of flow alerts, using an exact "
                                 "SHAP reference.",
        "Effort / risk": "4–5 weeks. Risk: API cost and reproducibility, which needs fixed model versions and "
                         "logged prompts.",
    },
    {
        "title": "P8. Analyst study (addresses N8)",
        "Idea": "Test whether explanation drift changes analysts' triage decisions.",
        "Method": "Within-subject study: participants triage alerts with original vs drifted (attacked) "
                  "explanations, and with vs without explanations. Measure decision accuracy, time and confidence. "
                  "The project's Streamlit app can serve as the study interface.",
        "Implementation": "A study page in the Streamlit app, randomisation and logging, and an ethics application.",
        "Expected contribution": "Links the robustness metrics to human impact, which the field's surveys "
                                 "repeatedly ask for.",
        "Effort / risk": "3–6 months, including ethics approval and recruitment. Highest impact, highest "
                         "overhead.",
    },
]

PLAN = [
    ["1", "P2 — model vs input instability", "3–4 weeks", "Low", "Short paper or workshop; strengthens the main manuscript"],
    ["2", "P3 — explanation defences, per alert", "6–8 weeks", "Medium", "Full paper (security-ML venue or journal)"],
    ["3", "P1 — traffic realisability", "6–8 weeks", "Medium–high", "Full paper; clearest separation from concurrent work"],
    ["4", "P4 — attack budget curves", "4–6 weeks", "Medium", "Can merge into P3 as the attack side"],
    ["5", "P5, P6, P7", "4–7 weeks each", "Medium", "Follow-on papers or journal extensions"],
    ["6", "P8 — analyst study", "3–6 months", "High", "Separate HCI/security paper"],
]

PROPOSAL_DOC_INTRO = [
    ("h1", "1. Purpose"),
    ("p", "This document turns the gaps that remain after the 2025–2026 literature (see the companion survey) "
          "into concrete studies for new publications. Each study builds on the code already in the project "
          "(dependency rules, coupled perturbation, explanation-directed attack, LIME and counterfactual "
          "explainers, record-level statistics). For each one it states the idea, method, implementation, "
          "expected contribution, effort and risk. A recommended order is given in Section 4."),
    ("p", "**Positioning note.** El-Mahmoud et al. (NeurIPS 2026 LXAI workshop) make the general point that "
          "domain-invalid states distort NIDS explanations, so that point is no longer novel. Every proposal "
          "below is framed relative to their work and to Caraker et al., Rajhans & Khawarey, Mia & Pritom and "
          "AL-Essa et al."),
    ("h1", "2. Open gaps after the 2025–2026 literature"),
    ("t", "Table 1. Remaining gaps, the recent work that leaves them open, and the proposal that addresses each.",
     ["#", "Open gap", "Evidence in recent literature", "Proposal"], GAPS_TABLE, [0.9, 6.0, 7.6, 2.1]),
    ("h1", "3. Proposed studies"),
]

PROPOSAL_DOC_END = [
    ("h1", "4. Recommended order"),
    ("p", "Order by cost, risk and how much each study protects the main manuscript's novelty:"),
    ("t", "Table 2. Suggested sequence of publications.",
     ["Order", "Study", "Effort", "Risk", "Output"], PLAN, [1.3, 5.2, 2.4, 2.1, 5.6]),
    ("b", [
        "**Before any new submission:** update docs/manuscript.md to cite El-Mahmoud et al., Caraker et al., "
        "Rajhans & Khawarey and Mia & Pritom, and narrow the novelty statement as described in Section 1.",
        "**P2 first:** it reuses almost all existing code and tests a published mechanism that could otherwise "
        "be raised by reviewers as an alternative explanation for the main result.",
        "**P3 and P4 together** make one strong attack-and-defence paper.",
        "**P1** gives the clearest separation from concurrent work and answers the most common reviewer "
        "objection to feature-space studies (\"can this traffic exist?\").",
    ]),
    ("h1", "5. Shared requirements for all proposals"),
    ("b", [
        "Matched cells, record-level cluster bootstrap and full-pipeline seeds, as in the existing experiments.",
        "Report the explainer and model noise floors next to every drift number.",
        "Query-matched baselines for every attack.",
        "Coverage (eligibility) reported for every condition.",
        "Code, rules and configurations released, which the recent papers often do not do (El-Mahmoud et al. "
        "list missing splits, seeds and predicate lists as a replication limit).",
    ]),
]
PROPOSAL_REFS = ["elmahmoud", "caraker", "rajhans", "mia", "alessa", "gopa", "tolay", "grini", "frontiers",
                 "crossds", "iiot", "netflow", "shapreg", "ensembleshap", "interval"]


def build_one(title, subtitle, blocks, ref_keys, stem, proposals=None, tail=None):
    doc = styled_document()
    doc.add_paragraph(title, style="Title")
    para(doc, subtitle, size=10, color=MUTED, space_after=12)
    render(doc, blocks)
    for p in proposals or []:
        doc.add_heading(p["title"], level=2)
        for label in ("Idea", "Method"):
            pp = doc.add_paragraph()
            add_runs(pp, f"**{label}.** ")
            add_runs(pp, p[label])
            pp.paragraph_format.space_after = Pt(5)
        for t in p.get("bullets", []):
            bullet(doc, t)
        for label in ("Method (cont.)", "Implementation", "Expected contribution", "Effort / risk"):
            if label in p:
                pp = doc.add_paragraph()
                add_runs(pp, f"**{label.replace(' (cont.)', '')}.** " if label != "Method (cont.)" else "")
                add_runs(pp, p[label])
                pp.paragraph_format.space_after = Pt(5)
    render(doc, tail or [])
    refs(doc, [REFS[k] for k in ref_keys])
    out = DOCS / f"{stem}.docx"
    doc.save(out)
    pdf = convert(out)
    print("written", out, "and", pdf)


def main():
    build_one("Recent Literature Survey (2025–2026): Explanation Robustness in ML-Based Intrusion Detection",
              f"XAI-IDS mini-project · update to the literature survey · {DATE}",
              SURVEY, SURVEY_REFS, "Recent_Literature_Survey_2025_2026")
    build_one("Open Gaps and Proposed Studies for New Publications",
              f"XAI-IDS mini-project · research agenda from the 2025–2026 literature · {DATE}",
              PROPOSAL_DOC_INTRO, PROPOSAL_REFS, "Open_Gaps_and_Proposed_Publications",
              proposals=PROPOSALS, tail=PROPOSAL_DOC_END)


if __name__ == "__main__":
    main()
