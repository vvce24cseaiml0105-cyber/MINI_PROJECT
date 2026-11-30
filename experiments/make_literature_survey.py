"""
Build docs/Literature_Survey.docx: literature survey for the XAI-IDS explanation-robustness project.

Bibliographic details were checked on 2026-11-26 (manuscript reference list) and 2026-11-29 (web
search against publisher, arXiv, DBLP or proceedings pages). Works known only from abstracts are
described at abstract level. Entries marked † could not be checked against the publisher's page.

Usage:
    python -m experiments.make_literature_survey
"""

import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.make_gap_report import add_runs, para, bullet, table, caption, INK, MUTED, ACCENT  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "Literature_Survey.docx"


def styled_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    st = doc.styles
    st["Normal"].font.name = "Calibri"
    st["Normal"].font.size = Pt(10.5)
    st["Normal"].font.color.rgb = INK
    st["Normal"].paragraph_format.line_spacing = 1.1
    for name, size in (("Title", 20), ("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11)):
        s = st[name]
        s.font.name = "Calibri"
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = ACCENT
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        s.paragraph_format.space_after = Pt(5)
        rpr = s.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(a), "Calibri")
    return doc


# --------------------------------------------------------------------------- content
TITLE = "Literature Survey: Robustness of Explanations in Machine-Learning Intrusion Detection"
SUBTITLE = ("XAI-IDS mini-project · CICIDS2017 · XGBoost · SHAP · survey draft · 29 November 2026")

# Each section: (heading, level, [paragraph | ("bullets", [...]) | ("table", key)])
SECTIONS = [
    ("1. Introduction", 1, [
        "Machine-learning intrusion detection systems (IDS) are increasingly paired with explanation methods so "
        "that a security analyst can see why a flow was flagged. An explanation is only useful if it is "
        "reliable: if a small, realistic change to a flow leaves the alert unchanged but rewrites the reasons "
        "given for it, the analyst may investigate the wrong indicators, or an attacker may use the "
        "explanation to hide what gives the attack away.",
        "This project measures how stable SHAP explanations of a flow-based detector are under perturbations "
        "that keep the prediction, and how two design choices in that measurement change the answer: whether "
        "perturbed flows respect the arithmetic dependencies between flow features, and whether the "
        "prediction's confidence (not only its label) must be preserved. This survey reviews the literature "
        "that bears on those questions. Five questions guide it:",
        ("bullets", [
            "**Q1.** What do explainable-IDS studies explain, with which methods, and how do they evaluate the "
            "explanations?",
            "**Q2.** What is known about the robustness of explanations in general machine learning: how it is "
            "measured, and how explanations can be manipulated?",
            "**Q3.** How does adversarial-ML research on network intrusion detection model realistic, feasible "
            "perturbations?",
            "**Q4.** Which studies measure explanation robustness for IDS specifically, and with what protocol?",
            "**Q5.** Which data and evaluation-methodology problems limit conclusions in this area?",
        ]),
    ]),
    ("2. Survey method", 1, [
        "**Sources.** IEEE Xplore, ACM Digital Library, arXiv, the USENIX, NeurIPS, ICML, AAAI and IJCAI "
        "proceedings, and MDPI and Springer journals, searched through general web search. The reference lists "
        "of the two 2026 papers analysed in the project's gap report (Gopa & Shalini; AL-Essa et al.) were "
        "followed backwards.",
        "**Search terms.** Combinations of \"explainable intrusion detection\", \"SHAP\", \"LIME\", "
        "\"explanation robustness / stability\", \"adversarial attack on explanations\", \"feasible / "
        "constrained / problem-space adversarial examples\", \"network intrusion detection\", \"CICIDS2017 "
        "errors\", and \"counterfactual explanation robustness\".",
        "**Inclusion.** Peer-reviewed papers and widely cited preprints that (a) propose or evaluate an "
        "explanation method used for IDS or security data, (b) measure or attack explanation robustness, "
        "(c) constrain adversarial perturbations to feasible inputs in network or tabular security domains, "
        "or (d) document dataset or evaluation flaws that affect IDS results. Foundational method papers "
        "(SHAP, LIME, Integrated Gradients, counterfactuals, FGSM/PGD) are included as background.",
        "**Verification.** Bibliographic details were checked against publisher, proceedings, arXiv or DBLP "
        "pages. Several 2025–2026 works were read only at abstract level. They are described only at that "
        "level, and the comparison table marks them. Two entries could not be checked against the publisher "
        "and are marked †. Full texts were read for AL-Essa et al. (2026), Gopa and Shalini (2026) and Tolay "
        "(2026).",
    ]),
    ("3. Background", 1, []),
    ("3.1 Machine learning for network intrusion detection", 2, [
        "Sommer and Paxson (2010) argued that intrusion detection differs from the settings where machine "
        "learning usually succeeds: errors are very costly, traffic is highly diverse, ground truth is scarce, "
        "and the gap between a statistical anomaly and an actionable alert is wide. They called for detectors "
        "whose outputs operators can interpret, which explainable-IDS research now takes up. Arp et al. (2022) "
        "reviewed 30 papers from top security venues and identified ten recurring pitfalls, including sampling "
        "bias, data snooping, spurious correlations and inappropriate baselines. They showed empirically that "
        "these pitfalls can produce unrealistic performance and misleading interpretations. Both papers are a "
        "reminder that a high detection score on a benchmark is weak evidence of operational value. The same "
        "applies to explanation-robustness scores.",
    ]),
    ("3.2 Benchmark datasets and their quality", 2, [
        "**KDD Cup 99 and NSL-KDD.** Tavallaee et al. (2009) showed that KDD Cup 99 contains a very large share "
        "of redundant records that bias evaluation. They released NSL-KDD, a de-duplicated subset. NSL-KDD "
        "remains common in XAI-IDS work (e.g. Wang et al., 2020; Mane & Rao, 2021; Gopa & Shalini, 2026), "
        "although its traffic dates from 1998–1999.",
        "**UNSW-NB15.** Moustafa and Slay (2015) generated traffic with the IXIA PerfectStorm tool, mixing "
        "normal activity with nine synthetic attack families.",
        "**CICIDS2017.** Sharafaldin et al. (2018) captured five days of benign and attack traffic on a testbed "
        "and extracted about 80 flow features with CICFlowMeter. It is the dataset used in this project and by "
        "AL-Essa et al. (2026). Its quality has been examined closely. Engelen et al. (2021) found errors in "
        "attack generation, feature extraction and labelling, and released corrected tooling and data. Lanvin "
        "et al. (2023) showed that such errors change measured detection performance. Liu et al. (2022†) "
        "reported further error prevalence in CICIDS2017 and CSE-CIC-IDS2018.",
        "Two consequences matter for explanation studies. First, flow features are computed from shared root "
        "quantities (packet counts, byte totals, durations, extremes), so they obey arithmetic identities, and "
        "extraction quirks become part of the data. Second, attack tools generate highly repetitive flows. A "
        "random train/test split can then place near-copies of training flows in the test set, which "
        "inflates accuracy. This project found exactly that for CICIDS2017 brute-force traffic, even under a "
        "temporal split.",
    ]),
    ("3.3 Explanation methods", 2, [
        "**Feature attribution.** SHAP (Lundberg & Lee, 2017) attributes a prediction to features using "
        "Shapley values. KernelSHAP estimates them by sampling feature coalitions and is therefore stochastic. "
        "TreeSHAP (Lundberg et al., 2020) computes them exactly for tree ensembles in polynomial time, and the "
        "attributions satisfy local accuracy: the model's raw output equals the base value plus the sum of "
        "attributions. Integrated Gradients (Sundararajan et al., 2017) integrates gradients along a path from "
        "a baseline and needs a differentiable model.",
        "**Local surrogates.** LIME (Ribeiro et al., 2016) fits a sparse linear model to the black box's "
        "predictions on random samples around the input. Its explanation depends on the random samples. "
        "Visani et al. (2022) showed that repeated LIME runs under identical conditions can disagree, and "
        "proposed stability indices to quantify this.",
        "**Counterfactuals.** A counterfactual explanation states a small change to the input that would "
        "change the decision (Wachter et al., 2018). DiCE (Mothilal et al., 2020) generates diverse, feasible "
        "counterfactual sets. For an analyst, a counterfactual answers \"what would have made this flow look "
        "benign?\", which makes it useful for triage and potentially for evasion.",
        "**Global summaries.** Dataset-level importance (mean |SHAP|, permutation importance as in DALEX) "
        "summarises model behaviour, but a stable global summary can hide unstable per-alert explanations.",
    ]),
    ("4. Explainable intrusion detection (Q1)", 1, [
        "Three surveys map the field. Neupane et al. (2022) review black-box and white-box approaches to "
        "explainable IDS, propose a human-in-the-loop architecture, and call for a definition of explainability "
        "for IDS, explanations tailored to different stakeholders, and metrics for evaluating explanations. "
        "Capuano et al. (2022) review more than 300 papers on XAI across cybersecurity tasks and describe XAI "
        "as a double-edged sword: it improves security practice, but it can also expose the system to "
        "adversaries. Moustafa et al. (2023) survey explainable anomaly-based intrusion detection for IoT "
        "networks and its open challenges.",
        "Primary studies mostly apply post-hoc explainers to a trained detector and inspect the result. Wang et "
        "al. (2020) used SHAP to give local and global explanations of an IDS on NSL-KDD. Mane and Rao (2021) "
        "compared several explainers, including SHAP and LIME, for a deep IDS on NSL-KDD. Hermosilla et al. "
        "(2025) compare the stability and coherence of SHAP and LIME explanations for XGBoost and TabNet "
        "detectors on UNSW-NB15. Warnecke et al. (2020) proposed general criteria for explanation methods in "
        "security, including stability and robustness alongside descriptive accuracy, sparsity, efficiency "
        "and completeness. They found that explanation methods differ markedly on these criteria.",
        "**Observation.** Most explainable-IDS work evaluates explanations on clean data, by plausibility to "
        "experts or by consistency with known attack signatures. Few studies quantify how explanations change "
        "when the input changes. This matches the surveys' call for evaluation metrics.",
    ]),
    ("5. Robustness and manipulation of explanations (Q2)", 1, []),
    ("5.1 Measuring robustness", 2, [
        "Alvarez-Melis and Jaakkola (2018) framed explanation robustness as local Lipschitz stability and showed "
        "that LIME and SHAP can be unstable even for small input changes. Yeh et al. (2019) formalised "
        "explanation sensitivity and infidelity and showed that the two trade off: the least sensitive "
        "explanation is a trivial constant. Robustness therefore has to be read together with faithfulness. "
        "Ghorbani et al. (2019) introduced top-k intersection to compare attributions before and after a "
        "perturbation. Kamath et al. (2024) argue that top-k intersection over-penalises small, local "
        "re-orderings and propose locality-aware alternatives. Common practice, followed by AL-Essa et al. "
        "(2026), Tolay (2026) and this project, is to report several measures together: a set-overlap measure, "
        "cosine similarity and an L1-type distance.",
        "For stochastic explainers, any measured change mixes perturbation effect and estimator noise. Visani et "
        "al. (2022) quantified this for LIME. The general lesson is that a robustness number for a sampling "
        "explainer needs its own noise floor next to it.",
    ]),
    ("5.2 Manipulating explanations", 2, [
        "A second line of work shows that explanations can be changed deliberately while predictions stay "
        "the same:",
        ("bullets", [
            "**Input perturbations.** Ghorbani et al. (2019) found perturbations that keep a neural network's "
            "prediction while substantially changing its saliency map. Dombrowski et al. (2019) showed that "
            "saliency maps can be steered to an arbitrary target with nearly imperceptible input changes that "
            "keep the output approximately constant, linked this to the geometry of the network, and proposed "
            "smoothing remedies.",
            "**Joint attacks.** Zhang et al. (2020) built ADV², attacks that fool a deep classifier and its "
            "interpreter at the same time, so that the adversarial input also receives a plausible "
            "explanation.",
            "**Model manipulation.** Slack et al. (2020) built \"scaffolded\" classifiers that behave in a "
            "biased way on real inputs but look innocuous to LIME and SHAP, by detecting the off-manifold "
            "samples these explainers generate. Slack et al. (2021) showed that counterfactual explanations "
            "can be manipulated too: a model can be trained so that a slight perturbation of the input yields "
            "much cheaper recourse for chosen groups.",
            "**Measurement validity.** Adebayo et al. (2018) showed that some saliency methods produce similar "
            "maps after the model's weights are randomised, so a visually plausible explanation is not "
            "evidence that it reflects the model.",
        ]),
        "Most of this work is on images and neural networks, where perceptual similarity bounds the "
        "perturbation. For tabular security data no such perceptual bound exists, so what counts as a "
        "\"small\" or \"plausible\" change has to come from domain constraints. Section 6 covers those.",
    ]),
    ("6. Adversarial attacks on NIDS and feasibility constraints (Q3)", 1, [
        "Gradient attacks such as FGSM (Goodfellow et al., 2015), PGD (Madry et al., 2018) and Carlini–Wagner "
        "(Carlini & Wagner, 2017), and ensembles such as AutoAttack (Croce & Hein, 2020), were designed for "
        "differentiable models on continuous inputs. Rosenberg et al. (2021) survey how such attacks and "
        "defences carry over to security applications.",
        "A consistent finding is that unconstrained feature-space attacks overstate what an attacker can do "
        "against a NIDS:",
        ("bullets", [
            "Apruzzese et al. (2022) model the capabilities an attacker needs for a feasible attack on ML-based "
            "NIDS and show that many published attacks assume unrealistic knowledge or control.",
            "Pierazzi et al. (2020) formalise problem-space attacks: a feature-space perturbation must "
            "correspond to a real object, and changing one property drags along side-effect features.",
            "Chernikova and Oprea (2022, FENCE) generate evasion attacks that respect feature dependencies in "
            "network-traffic and malicious-domain classifiers.",
            "Simonetto et al. (2022) give a unified framework for attacks and defences in constrained feature "
            "spaces, including a multi-objective search (MoEvA2). They report that unconstrained "
            "state-of-the-art attacks can fail to produce a single feasible example.",
            "Sheatsley et al. (2022) study adversarial examples in constrained domains such as network "
            "intrusion detection. Vitorino et al. (2022) propose adaptive perturbation patterns for realistic "
            "adversarial learning in IDS.",
            "Grini et al. (2025) evaluate constrained network attacks with dependency validation and report "
            "large drops in attack success once constraints are enforced.",
        ]),
        "**Relevance.** All of this work targets the prediction (attack success). The same feasibility "
        "argument applies to explanation-robustness tests: if the perturbed flow could never be produced by a "
        "flow meter, the measured explanation change describes inputs the detector never sees. To our "
        "knowledge from the sources reviewed, constraint-aware perturbation has not been brought into "
        "explanation-robustness measurement for IDS, apart from the clipping and non-negativity used by Tolay "
        "(2026). This is the gap the project's dependency rules address.",
    ]),
    ("7. Explanation robustness in intrusion detection (Q4)", 1, [
        "Early work used explanations defensively. Fidel et al. (2020) detect adversarial examples from their "
        "SHAP signatures, and Tcydenova et al. (2021) use LIME to detect adversarial attacks on an IDS. Both "
        "assume that attributions respond to perturbations in a stable, characteristic way. Later studies "
        "examine that assumption directly:",
        ("bullets", [
            "**AL-Essa et al. (2026)** measure SHAP, Integrated Gradients and DALEX drift under FGSM and PGD on "
            "CICIDS2017 (refined release) and CICMalMem22 with a neural detector. They report drift separately "
            "for inputs whose label is preserved and those whose label flips. With the label preserved, "
            "SHAP's mean top-5 overlap is 0.79–0.80 on CICIDS2017 and 0.59–0.63 on CICMalMem22. Their stated "
            "future work is explanation-directed attacks that keep label and confidence, domain constraints "
            "on derived flow statistics, and other explanation paradigms. They also note that part of their "
            "KernelSHAP drift may be estimator noise.",
            "**Gopa and Shalini (2026)** attack a Random Forest on NSL-KDD with FGSM/PGD and report that "
            "adversarial training restores accuracy while preserving SHAP stability. Their stability measure "
            "compares global mean |SHAP| values, it does not separate flipped from preserved predictions, and "
            "it does not say how gradients were obtained for a tree model.",
            "**Tolay (2026)** measures TreeSHAP stability for three tree models on CICIoT2023 under "
            "prediction-preserving Gaussian noise (|Δp| ≤ 0.05), with top-5 Jaccard, cosine and L1 metrics and "
            "a bootstrap over base records. Derived features are not recomputed, and the tolerance is fixed.",
            "**Munilla and Khammas (2026)** evaluate SHAP and LIME for IoT IDS under DeepFool perturbations.",
            "**Bouke et al. (2026)** report Spearman correlations of 0.84–0.94 between global SHAP rankings "
            "across cross-validation folds on four benchmarks, which concerns stability across training "
            "data rather than input perturbations.",
            "**Ismail et al. (†)** report a stability analysis of explanations for hybrid detectors under "
            "zero-day conditions.",
        ]),
        ("table", "compare"),
    ]),
    ("8. Evaluation-methodology issues (Q5)", 1, [
        "Across the reviewed IDS studies, several methodological weaknesses recur. Each could change a "
        "robustness conclusion:",
        ("bullets", [
            "**Infeasible inputs.** Perturbations are bounded by an ℓ∞ budget or added as independent noise per "
            "feature. Arithmetic relations between features (rates, means, extremes) are not maintained "
            "(Section 6).",
            "**Label as the only invariant.** Studies keep or partition by the predicted label. Confidence "
            "is either ignored or fixed to a single probability tolerance. For detectors with saturated "
            "probabilities a probability tolerance removes almost nothing, while a log-odds tolerance is "
            "partly a filter on the explanation itself, because SHAP attributions sum to the log-odds.",
            "**Unreported noise floor.** Sampling explainers (KernelSHAP, LIME) are compared across runs "
            "without measuring how much they change on an identical input (Visani et al., 2022; AL-Essa et "
            "al., 2026).",
            "**Global or illustrative evidence.** Some claims rest on global importance averages or on a "
            "few selected samples instead of per-record distributions.",
            "**Statistics.** Results are often given as single runs or mean ± SD over samples from one "
            "model, with no record-level or between-run uncertainty and no matched comparison between "
            "conditions.",
            "**Data leakage and dataset errors.** Near-duplicate flows and labelling errors in benchmark data "
            "(Engelen et al., 2021; Lanvin et al., 2023; Arp et al., 2022) can make detection look easy and "
            "affect which records are studied.",
        ]),
    ]),
    ("9. Synthesis and research gaps", 1, [
        "The literature supports four conclusions. (1) Explanations used in IDS are rarely evaluated for "
        "stability, although the surveys ask for it. (2) In general ML, explanations can be both fragile and "
        "deliberately manipulated, but this evidence comes mostly from images and neural networks. "
        "(3) Adversarial-NIDS research has shown that feasibility constraints change conclusions about "
        "attack success. (4) The few studies that measure explanation robustness for IDS use unconstrained "
        "perturbations and label-only invariants. From these, the following gaps motivate the project:",
        ("table", "gaps"),
        "The project's own results for these gaps are reported in the manuscript (docs/manuscript.md) and in "
        "the gap report (docs/Gap_Analysis_and_Solutions.docx).",
    ]),
    ("10. Conclusion", 1, [
        "Research on explainable IDS has moved from showing explanations to asking whether they can be trusted "
        "under change. The tools needed to answer that question come from three separate literatures: "
        "explanation robustness and manipulation (general ML), feasible adversarial examples (security ML), "
        "and dataset critique (NIDS benchmarks). They have rarely been combined. A credible "
        "explanation-robustness study for flow-based IDS should use feasible, dependency-consistent "
        "perturbations, state its prediction and confidence invariants and their scale, report the "
        "explainer's noise floor, measure per-alert explanations with several metrics, give record-level "
        "uncertainty across independent pipeline runs, and check its data for leakage. The literature also "
        "lacks evidence about the human side: whether analysts notice drifted explanations, and whether "
        "drift changes their decisions.",
    ]),
]

COMPARE_HEADER = ["Study", "Data", "Model / explainer", "Perturbation", "Feasibility constraints",
                  "Invariant kept", "Metrics, uncertainty"]
COMPARE = [
    ["Fidel et al. 2020*", "Images, IDS", "DNN / SHAP", "Adversarial examples", "None", "–", "Detection rate"],
    ["Tcydenova et al. 2021*", "IDS", "ML / LIME", "Adversarial examples", "None", "–", "Detection rate"],
    ["Hermosilla et al. 2025*", "UNSW-NB15", "XGBoost, TabNet / SHAP, LIME", "Clean data (stability, coherence)",
     "–", "–", "Stability and coherence measures"],
    ["Munilla & Khammas 2026*", "IoT IDS", "– / SHAP, LIME", "DeepFool", "Not stated in abstract", "–", "–"],
    ["Bouke et al. 2026*", "4 benchmarks incl. CICIDS2017", "– / SHAP (global)", "CV folds (no input perturbation)",
     "–", "–", "Spearman ρ of rankings"],
    ["Gopa & Shalini 2026", "NSL-KDD", "Random Forest / SHAP", "FGSM, PGD (ε = 0.2)", "None",
     "None (flips included)", "Δ global mean |SHAP|; no intervals"],
    ["AL-Essa et al. 2026", "CICIDS2017 (refined), CICMalMem22", "DNN / KernelSHAP, IG, DALEX", "FGSM, PGD (ℓ∞)",
     "[0, 1] range only", "Label (kept vs flipped)", "Top-k, cosine, L1; mean ± SD"],
    ["Tolay 2026", "CICIoT2023", "DT, RF, XGBoost / TreeSHAP", "Gaussian noise on 9 features",
     "Clipping, non-negativity", "Label + |Δp| ≤ 0.05", "Top-5 Jaccard, cosine, L1; record bootstrap"],
    ["This project", "CICIDS2017 Tue, Wed", "XGBoost / TreeSHAP; LIME, counterfactual",
     "Observed values, single vs coupled; explanation-directed search", "31 CICFlowMeter rules, coupled recomputation",
     "Label; |ΔP| and |Δlog-odds| profiles", "ERS, cosine, top-5; record bootstrap, 2–5 pipeline seeds"],
]

GAPS_HEADER = ["#", "Gap in the literature", "Evidence", "How the project responds"]
GAPS = [
    ["1", "Explanation-robustness tests use perturbations that ignore dependencies between flow features",
     "Sections 6–8; AL-Essa et al. future work 2", "31 validated CICFlowMeter rules; coupled perturbation that "
     "recomputes derived features; matched single-vs-coupled comparison"],
    ["2", "Only the label is held fixed; the scale of confidence tolerances is not examined",
     "Section 8; Tolay (single |Δp|)", "Probability and log-odds tolerance profiles, with coverage and a "
     "circularity check based on SHAP additivity"],
    ["3", "Explainer noise floor not reported for sampling explainers",
     "Visani et al.; AL-Essa et al. limitation", "Exact TreeSHAP (floor 0); LIME floor measured per record"],
    ["4", "No explanation-directed attacks on tabular NIDS under label and confidence preservation",
     "Section 5.2 (images only); AL-Essa et al. future work 1", "Black-box search against SHAP with random-walk "
     "control, unconstrained and dependency-consistent"],
    ["5", "Robustness studied for attribution methods only",
     "AL-Essa et al. future work 3; Slack et al. 2021", "LIME and a counterfactual explainer on the same "
     "perturbations"],
    ["6", "Weak statistics and leakage-prone splits", "Arp et al.; Section 8",
     "Record-level cluster bootstrap, full-pipeline seeds, temporal split, nearest-neighbour leakage check"],
    ["7", "No human-centred evaluation of explanation drift", "Neupane et al.; Gopa & Shalini future work",
     "Not addressed (stated as a limitation)"],
]

REFS = [
    "Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. Advances in Neural Information Processing Systems 31.",
    "AL-Essa, M., Atoum, M., Imran, M., ALi, W. A., Alassaf, N., & Alsaadi, M. S. (2026). Evaluating the robustness of explainable AI methods to adversarial attacks in intrusion and malware detection. Discover Artificial Intelligence, 6, 1811. https://doi.org/10.1007/s44163-026-02587-0",
    "Alvarez-Melis, D., & Jaakkola, T. S. (2018). On the robustness of interpretability methods. ICML Workshop on Human Interpretability in Machine Learning. arXiv:1806.08049.",
    "Apruzzese, G., Andreolini, M., Ferretti, L., Marchetti, M., & Colajanni, M. (2022). Modeling realistic adversarial attacks against network intrusion detection systems. Digital Threats: Research and Practice, 3(3), 31.",
    "Arp, D., Quiring, E., Pendlebury, F., Warnecke, A., Pierazzi, F., Wressnegger, C., Cavallaro, L., & Rieck, K. (2022). Dos and don'ts of machine learning in computer security. 31st USENIX Security Symposium, 3971–3988.",
    "Bouke, M. A., Sayeed, M. S., Heng, S.-H., Abdullah, A., & Othman, M. (2026). Multi-level distributional entropy from flow summary statistics for explainable network intrusion detection. arXiv:2606.29797.",
    "Capuano, N., Fenza, G., Loia, V., & Stanzione, C. (2022). Explainable artificial intelligence in cybersecurity: A survey. IEEE Access, 10, 93575–93600.",
    "Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. IEEE Symposium on Security and Privacy, 39–57.",
    "Chernikova, A., & Oprea, A. (2022). FENCE: Feasible evasion attacks on neural networks in constrained environments. ACM Transactions on Privacy and Security, 25(4), 34. https://doi.org/10.1145/3544746",
    "Croce, F., & Hein, M. (2020). Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks. Proceedings of ICML, 2206–2216.",
    "Dombrowski, A.-K., Alber, M., Anders, C., Ackermann, M., Müller, K.-R., & Kessel, P. (2019). Explanations can be manipulated and geometry is to blame. Advances in Neural Information Processing Systems 32.",
    "Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: The CICIDS2017 case study. IEEE Security and Privacy Workshops (SPW), 7–12.",
    "Fidel, G., Bitton, R., & Shabtai, A. (2020). When explainability meets adversarial learning: Detecting adversarial examples using SHAP signatures. International Joint Conference on Neural Networks (IJCNN), 1–8.",
    "Ghorbani, A., Abid, A., & Zou, J. (2019). Interpretation of neural networks is fragile. Proceedings of AAAI, 33(01), 3681–3688.",
    "Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. International Conference on Learning Representations.",
    "Gopa, P., & Shalini, T. G. (2026). Adversarial robustness and explainability in intrusion detection systems: Maintaining XAI integrity under adversarial attacks. International Conference on Air Defense and Security (ICADS). https://doi.org/10.1109/ICADS69450.2026.11545463",
    "Grini, A., Taheri, O., El Khamlichi, B., & El Fallah-Seghrouchni, A. (2025). Constrained network adversarial attacks: Validity, robustness, and transferability. arXiv:2505.01328.",
    "Hermosilla, P., Berríos, S., & Allende-Cid, H. (2025). Explainable AI for forensic analysis: A comparative study of SHAP and LIME in intrusion detection models. Applied Sciences, 15(13), 7329.",
    "† Ismail, S. M. M., Ahmed, M. U., & Begum, S. Evaluating explainable hybrid intrusion detection models under zero-day conditions. Venue and year to be confirmed.",
    "Kamath, S., Mittal, S., Deshpande, A., & Balasubramanian, V. N. (2024). Rethinking robustness of model attributions. Proceedings of AAAI. arXiv:2312.10534.",
    "Lanvin, M., Gimenez, P.-F., Han, Y., Majorczyk, F., Mé, L., & Totel, É. (2023). Errors in the CICIDS2017 dataset and the significant differences in detection performances it makes. CRiSIS 2022, LNCS 13857, Springer.",
    "† Liu, L., Engelen, G., Lynar, T., Essam, D., & Joosen, W. (2022). Error prevalence in NIDS datasets: A case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE Conference on Communications and Network Security (CNS).",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems 30.",
    "Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56–67.",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. International Conference on Learning Representations.",
    "Mane, S., & Rao, D. (2021). Explaining network intrusion detection system using explainable AI framework. arXiv:2103.07110.",
    "Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. Conference on Fairness, Accountability, and Transparency (FAT*), 607–617.",
    "Moustafa, N., & Slay, J. (2015). UNSW-NB15: A comprehensive data set for network intrusion detection systems. Military Communications and Information Systems Conference (MilCIS), 1–6.",
    "Moustafa, N., Koroniotis, N., Keshk, M., Zomaya, A. Y., & Tari, Z. (2023). Explainable intrusion detection for cyber defences in the Internet of Things: Opportunities and solutions. IEEE Communications Surveys & Tutorials, 25(3), 1775–1807.",
    "Munilla, J., & Khammas, R. M. (2026). Evaluation of explainable AI in IoT intrusion detection systems under DeepFool adversarial conditions. Sensors, 26(10), 2924.",
    "Neupane, S., Ables, J., Anderson, W., Mittal, S., Rahimi, S., Banicescu, I., & Seale, M. (2022). Explainable intrusion detection systems (X-IDS): A survey of current methods, challenges, and opportunities. IEEE Access, 10, 112392–112415.",
    "Pierazzi, F., Pendlebury, F., Cortellazzi, J., & Cavallaro, L. (2020). Intriguing properties of adversarial ML attacks in the problem space. IEEE Symposium on Security and Privacy, 1332–1349.",
    "Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). \"Why should I trust you?\": Explaining the predictions of any classifier. Proceedings of ACM SIGKDD, 1135–1144.",
    "Rosenberg, I., Shabtai, A., Elovici, Y., & Rokach, L. (2021). Adversarial machine learning attacks and defense methods in the cyber security domain. ACM Computing Surveys, 54(5).",
    "Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. Proceedings of ICISSP, 108–116.",
    "Sheatsley, R., Papernot, N., Weisman, M., Verma, G., & McDaniel, P. (2022). Adversarial examples in constrained domains. Journal of Computer Security. arXiv:2011.01183.",
    "Simonetto, T., Dyrmishi, S., Ghamizi, S., Cordy, M., & Le Traon, Y. (2022). A unified framework for adversarial attack and defense in constrained feature space. Proceedings of IJCAI, 1313–1319.",
    "Slack, D., Hilgard, S., Jia, E., Singh, S., & Lakkaraju, H. (2020). Fooling LIME and SHAP: Adversarial attacks on post hoc explanation methods. AAAI/ACM Conference on AI, Ethics, and Society (AIES), 180–186.",
    "Slack, D., Hilgard, S., Lakkaraju, H., & Singh, S. (2021). Counterfactual explanations can be manipulated. Advances in Neural Information Processing Systems 34.",
    "Sommer, R., & Paxson, V. (2010). Outside the closed world: On using machine learning for network intrusion detection. IEEE Symposium on Security and Privacy, 305–316.",
    "Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. Proceedings of ICML, 3319–3328.",
    "Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99 data set. IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA), 1–6.",
    "Tcydenova, E., Kim, T. W., & Lee, C. (2021). Detection of adversarial attacks in AI-based intrusion detection systems using explainable AI. Human-centric Computing and Information Sciences, 11, 35.",
    "Tolay, A. (2026). Beyond detection accuracy: Measuring explanation cost, stability, and utility for resource-aware IoT intrusion detection. arXiv:2608.10349.",
    "Visani, G., Bagli, E., Chesani, F., Poluzzi, A., & Capuzzo, D. (2022). Statistical stability indices for LIME: Obtaining reliable explanations for machine learning models. Journal of the Operational Research Society, 73(1), 91–101.",
    "Vitorino, J., Oliveira, N., & Praça, I. (2022). Adaptative perturbation patterns: Realistic adversarial learning for robust intrusion detection. Future Internet, 14(4), 108.",
    "Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. Harvard Journal of Law & Technology, 31(2).",
    "Wang, M., Zheng, K., Yang, Y., et al. (2020). An explainable machine learning framework for intrusion detection systems. IEEE Access, 8, 73127–73141.",
    "Warnecke, A., Arp, D., Wressnegger, C., & Rieck, K. (2020). Evaluating explanation methods for deep learning in security. IEEE European Symposium on Security and Privacy (EuroS&P), 158–174.",
    "Yeh, C.-K., Hsieh, C.-Y., Suggala, A. S., Inouye, D. I., & Ravikumar, P. (2019). On the (in)fidelity and sensitivity of explanations. Advances in Neural Information Processing Systems 32.",
    "Zhang, X., Wang, N., Shen, H., et al. (2020). Interpretable deep learning under fire. 29th USENIX Security Symposium, 1659–1676.",
]


def build():
    doc = styled_document()
    doc.add_paragraph(TITLE, style="Title")
    para(doc, SUBTITLE, size=10, color=MUTED, space_after=12)
    for heading, level, blocks in SECTIONS:
        doc.add_heading(heading, level=level)
        for b in blocks:
            if isinstance(b, str):
                para(doc, b)
            elif b[0] == "bullets":
                for t in b[1]:
                    bullet(doc, t)
            elif b == ("table", "compare"):
                caption(doc, "Table 1. Studies closest to this project. * = described from the abstract or "
                             "publisher summary only; \"–\" = not reported there.")
                table(doc, COMPARE_HEADER, COMPARE, [2.5, 2.3, 2.6, 2.6, 2.4, 2.1, 2.1], font=8)
            elif b == ("table", "gaps"):
                caption(doc, "Table 2. Research gaps drawn from the survey and the project's response.")
                table(doc, GAPS_HEADER, GAPS, [0.7, 5.2, 4.2, 6.5], font=8.5)
    doc.add_heading("References", level=1)
    para(doc, "† = details could not be confirmed against the publisher's page.", size=9, color=MUTED)
    for r in REFS:
        p = para(doc, r, size=9.5, space_after=3)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
    doc.save(OUT)
    print("written", OUT)


if __name__ == "__main__":
    build()
