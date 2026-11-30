"""
Narrative for docs/Gap_Analysis_and_Solutions.docx (see make_gap_report.py).
Numbers quoted here come from reports/gaps/summary (G1-G3, run 2026-11-26/27) and
reports/paper_tables/tables.md; tables in the document are read from those files directly.
"""

SUMMARY_BULLETS = [
    "**Explanation-directed attack (new).** A black-box search that keeps the predicted label lowers SHAP "
    "similarity far more than a random walk with the same 96-query budget: ERS −0.11 to −0.13 on Tuesday "
    "and −0.18 to −0.20 on Wednesday, in every seed. Requiring the log-odds to stay within 0.1 cuts the "
    "attack's effect by about two thirds. On Tuesday the top-ranked feature (Destination Port, which the "
    "attacker cannot set) never changed. On Wednesday it changed for 31–43 % of records.",
    "**Dependency constraints (existing, now also inside the attack).** Unconstrained attacks end on flows "
    "that break CICFlowMeter's arithmetic in 99–100 % of runs. The dependency-consistent attack always "
    "ends on a valid flow, and it still reaches lower similarity, partly because consistent edits move "
    "more features.",
    "**Other explanation paradigms (new).** The effect of dependency-consistent perturbation is not "
    "specific to SHAP. It also lowers LIME agreement (ERS −0.019 Tuesday, −0.036 Wednesday) and "
    "counterfactual agreement (feature-set Jaccard −0.056 and −0.125), in every seed.",
    "**Noise floor.** Exact TreeSHAP has a noise floor of zero. LIME's is large: re-running LIME on the "
    "same input with a new seed gives ERS 0.71–0.74, the same as comparing it with a perturbed input "
    "(0.70–0.73). LIME drift is only measurable when both explanations use the same random seed. "
    "This supports AL-Essa et al.'s caveat that part of the SHAP drift they measured with KernelSHAP may "
    "be estimator noise.",
    "**Not solved:** analyst user study, comparison with gradient explanations of deep models, other "
    "datasets and throughput (Section 5).",
]

GAP_DETAIL = [
    {
        "title": "4.1 Gaps 1, 5 and 8: an explanation-directed attack that keeps label and confidence",
        "Gap": "AL-Essa et al. only use attacks that optimise the classifier loss, so their numbers describe "
               "drift that happens incidentally. Their first future-work item is an adversary that instead "
               "maximises attribution divergence \"subject to the constraint that the predicted label and its "
               "confidence are preserved\", which would give the worst case. Gopa and Shalini use FGSM and PGD "
               "on a Random Forest, which has no input gradient, and do not say how the gradient was obtained.",
        "Why it matters": "An analyst who sees an unchanged alert has no reason to doubt its explanation. If "
                          "an attacker can rewrite the explanation while keeping the alert and its score, "
                          "the explanation becomes a channel for misleading the analyst. Measuring only "
                          "incidental drift understates that risk.",
        "What we did": "We built src/explanation_attack.py, a black-box greedy search that needs only model "
                       "queries, so it works on tree ensembles. Starting from a correctly classified flow, each "
                       "of 6 steps proposes 16 one-feature edits. Feature values come from the training data, "
                       "and the edited features are limited to nine an attacker on the client side can "
                       "plausibly control (forward volume and packet sizes, timing, client TCP window). "
                       "A proposal is kept only if the label is unchanged and, under the confidence "
                       "constraints, the log-odds moved by at most 0.5 or 0.1. The search moves to the "
                       "proposal whose SHAP explanation is least similar to the original. A random walk with "
                       "the same budget is the control, so guided − random isolates the effect of optimising "
                       "against the explanation. Both are run unconstrained (single-feature edits) and "
                       "dependency-consistent (coupled edits that must pass all 31 flow rules).",
        "Result": "Optimising against the explanation works, under every constraint and in every seed "
                  "(Tables 1–2). With only the label kept, guided search lowers ERS by 0.11–0.13 on Tuesday "
                  "and 0.18–0.20 on Wednesday relative to the random walk, and top-5 overlap falls to "
                  "0.57–0.65. The confidence constraint is the strongest defence we measured: at "
                  "|Δlog-odds| ≤ 0.1 the guided-vs-random gap shrinks to 0.03 (Tuesday) and 0.06 (Wednesday).",
        "table": "attack",
        "after_table": [
            "**The top-ranked feature is harder to move than the rest.** On Tuesday every record's top feature "
            "is Destination Port, which is fixed by the target service and excluded from the attacker's "
            "features. It never changed, so the head of the explanation an analyst reads first stayed "
            "correct even when the top-5 set changed. On Wednesday the top feature varies (port, backward "
            "packet-length spread, packet rate), and guided search changed it for 31–43 % of records with "
            "only the label kept, and for 4–14 % at |Δlog-odds| ≤ 0.1.",
            "**Unconstrained attacks produce impossible flows.** 99–100 % of single-feature attack results "
            "violate at least one CICFlowMeter identity that the original flow satisfied (e.g. Flow Bytes/s "
            "no longer equals bytes ÷ duration). Every dependency-consistent result passes all rules.",
            "**Dependency-consistent attacks reach lower similarity, with a caveat.** Coupled − single is "
            "negative in every seed (ERS −0.04 to −0.06 Tuesday, −0.09 to −0.11 Wednesday, label only). "
            "But a coupled edit changes a root quantity and all features derived from it, so it moves the "
            "input further: the mean change is 52 vs 9 training-standard-deviation units on Tuesday. "
            "The guided − random comparison has no such confound, because both policies use the same mode "
            "and budget.",
            "**Comparison with AL-Essa et al.** They report a label-kept top-5 overlap of 0.79–0.80 for SHAP on "
            "CICIDS2017 under FGSM/PGD. Our guided search reaches 0.57–0.65. Detector, explainer and "
            "perturbation model all differ, so the numbers are not directly comparable. The point is "
            "qualitative: an attacker who targets the explanation does more damage than one who targets "
            "only the label.",
        ],
    },
    {
        "title": "4.2 Gap 2: dependency-consistent perturbations",
        "Gap": "AL-Essa et al. constrain perturbations only by the ℓ∞ budget and each feature's [0, 1] range, "
               "\"not by the joint semantics of the underlying domain\", and list domain constraints that "
               "preserve the dependencies among derived flow statistics as future work 2. Gopa and Shalini "
               "perturb all 41 NSL-KDD features with ε = 0.2, including categorical ones, with no constraints.",
        "What we did": "This was already the core of the project. src/network_constraints.py encodes 31 "
                       "CICFlowMeter relationships, each verified on 1.53 M flows from four capture days. "
                       "Examples: per-direction mean = bytes ÷ packets, min ≤ mean ≤ max, "
                       "Flow Bytes/s = bytes ÷ duration, IAT bounds, and an extraction quirk (rule S15: the "
                       "first forward packet is counted twice). src/coupled_perturbation.py changes a root "
                       "quantity and recomputes every derived feature. Candidates are rejected only for "
                       "rule violations they introduce. The new experiments reuse the same rules inside the "
                       "attack (Section 4.1) and for the other explainers (Section 4.3).",
        "Result": "On matched (record, feature) cells, dependency-consistent perturbation lowers SHAP "
                  "similarity in every seed: ERS −0.024 (Tuesday, 5 seeds), −0.022 (Tuesday temporal split), "
                  "−0.066 (Wednesday). About two thirds of the Tuesday effect remains after controlling for "
                  "the size of the input change (−0.016). Section 4.3 shows the same direction for LIME and "
                  "counterfactuals.",
    },
    {
        "title": "4.3 Gap 3: explanation paradigms beyond SHAP — surrogate and counterfactual",
        "Gap": "AL-Essa et al.'s third future-work item: extend the robustness analysis \"to further "
               "explanation paradigms, including surrogate models and counterfactual explanations\".",
        "What we did": "src/alt_explainers.py adds a **local surrogate** (LIME tabular, 5,000 samples, "
                       "weights for the attack class) and a **counterfactual** explainer. The counterfactual "
                       "takes the nearest training flow of the other class and copies its values into the "
                       "query one feature at a time, each time picking the feature that moves the log-odds "
                       "most, until the label flips. Its explanation is the ordered list of features that "
                       "had to change. Each record gets six (feature, candidate) slots, applied under both "
                       "perturbation modes, and all three explainers are compared on exactly the same "
                       "label-preserving pairs. LIME is stochastic, so it is run three ways: same input with "
                       "a new seed (its noise floor), perturbed input with a new seed, and perturbed input "
                       "with the same seed (common random numbers). Counterfactual robustness is measured by "
                       "the overlap of the two feature sets, whether the first feature is the same, and "
                       "whether the original counterfactual edit still flips the perturbed flow.",
        "Result": "All three paradigms agree on the direction of the dependency effect (Table 3, Figure 2).",
        "table": "alt",
        "after_table": [
            "**LIME is dominated by its own sampling noise.** With independent seeds, LIME's similarity on "
            "a perturbed input (ERS 0.70–0.73, top-5 0.68–0.72) equals its similarity on the same input "
            "re-explained with a new seed. Any study that compares LIME explanations computed with different "
            "seeds is measuring noise. With the same seed, the perturbation signal reappears: ERS 0.95–0.99, "
            "and coupled − single −0.019 (Tuesday) and −0.036 (Wednesday) in every seed.",
            "**Counterfactuals are the least stable of the three under consistent perturbation.** The set of "
            "features a counterfactual says must change shrinks in overlap by 0.056 (Tuesday) and 0.125 "
            "(Wednesday). On Wednesday the first feature changes for 13 % of coupled pairs, and the original "
            "counterfactual edit no longer flips the perturbed flow for 9 %. An analyst asking \"what would "
            "make this flow benign?\" can get a different answer after a small, consistent change.",
            "**SHAP shows the largest relative drop in ERS on Wednesday** (−0.069, vs −0.036 for LIME with "
            "common random numbers). LIME's linear surrogate averages over a neighbourhood, which smooths "
            "local changes. That is not evidence that LIME is more faithful to the model.",
        ],
    },
    {
        "title": "4.4 Gap 4: explainer noise floor",
        "Gap": "AL-Essa et al. estimate SHAP with KernelExplainer, which samples coalitions, and note that "
               "\"part of the larger drift measured for SHAP may reflect estimator variance rather than "
               "adversarial displacement\". They leave quantifying this floor to future work.",
        "What we did": "src/shap_repeatability.py explains the same inputs repeatedly, in batches, as float32 "
                       "and with a rebuilt explainer. For LIME the noise floor is measured per record in "
                       "every new run (Section 4.3).",
        "Result": "Exact TreeSHAP: maximum attribution difference 0 (under 10⁻⁹ in batch mode), so every "
                  "change we report comes from the input, not from the explainer. LIME: ERS 0.71–0.74 "
                  "between two runs on an identical input, about as low as after a perturbation. We cannot "
                  "measure KernelSHAP's floor in AL-Essa et al.'s setting. The LIME result shows that a "
                  "sampling explainer's floor can be as large as the effect being measured, which supports "
                  "their caveat. Our recommendation is to use an exact explainer where one exists, or to "
                  "report the floor next to every drift number.",
    },
    {
        "title": "4.5 Gaps 5 and 6: confidence preservation and perturbation strength",
        "Gap": "AL-Essa et al.'s worst-case attack is defined as preserving \"the predicted label and its "
               "confidence\", but their measurements only distinguish label kept from label flipped, at a "
               "single budget (ε = 0.01, with a separate ε sweep for IG). Gopa and Shalini use a single "
               "budget and do not separate the two cases at all.",
        "What we did": "src/confidence_validator.py filters perturbations by confidence on two scales: "
                       "probability (|ΔP| ≤ 0.01, 0.02, 0.05) and log-odds (|Δlog-odds| ≤ 0.1, 0.25, 0.5). "
                       "Robustness, and the share of cells each tolerance can still describe, are reported "
                       "for every tolerance. The new attack uses label-only, 0.5 and 0.1.",
        "Result": "On this detector, probability tolerances are nearly inert because P(attack) saturates near "
                  "0 or 1 (ERS change at most +0.002 on Tuesday). Log-odds tolerances raise similarity, but "
                  "at t = 0.1 they leave only 60–88 % of cells describable, and they are partly circular: by SHAP additivity "
                  "|Δlog-odds| ≤ ‖Δφ‖₁, and the two correlate at Spearman 0.81. In the attack, the log-odds "
                  "constraint is what limits the attacker most (Section 4.1). A confidence-preserving "
                  "attack is therefore much weaker than a label-preserving one, and studies should say "
                  "which one they mean.",
    },
    {
        "title": "4.6 Gap 7: per-alert stability instead of a global average",
        "Gap": "Gopa and Shalini define stability as the mean absolute change of each feature's mean |SHAP| "
               "over the test set (their Eq. 2). This global aggregate can stay constant while individual "
               "explanations change, because changes in opposite directions cancel. Their Figure 4 reports "
               "the same value (0.000012) for the baseline and the adversarially trained model, so it "
               "cannot support the claim that adversarial training preserved stability. They also average "
               "over inputs whose label flipped, where the explanation describes a different decision.",
        "What we did": "src/robustness_metrics.py compares the original and perturbed attribution vectors of "
                       "each record with ERS (1 − normalised L1), cosine similarity and top-5 overlap, as "
                       "AL-Essa et al. also do. Only label-preserving perturbations are measured, so every "
                       "number describes a change in the stated reason for the same alert.",
        "Result": "Per-record similarities differ between classes in ways a global average hides. Under "
                  "consistent perturbation, Tuesday BENIGN flows drop only from ERS 0.990 to 0.973. "
                  "Wednesday's slow-rate DoS classes drop from 0.955 to 0.87–0.88.",
    },
    {
        "title": "4.7 Gaps 9 and 10: realistic data and generalisation",
        "Gap": "Gopa and Shalini evaluate only on NSL-KDD (2009) and name CICIDS2017 validation as their main "
               "future work. They also note that robustness to new attack patterns is not shown.",
        "What we did": "All experiments use the real CICIDS2017 CSVs: Tuesday (FTP- and SSH-Patator) and "
                       "Wednesday (five DoS classes including Heartbleed). Exact duplicates are removed, and "
                       "preprocessing is fitted on training data only. Besides a random split we use a "
                       "blocked temporal split: earliest 75 % of each class for training, 5 % purge gap, "
                       "latest 20 % for testing. We also checked how close test flows are to training flows.",
        "Result": "Every main effect keeps its sign on the temporal split and on the second day. The data check "
                  "found a limitation of CICIDS2017 itself: brute-force attack flows are near-duplicates "
                  "throughout each attack episode (1-NN accuracy 99.2–99.7 % under both splits). Within-day "
                  "detection is therefore close to a lookup task, and high accuracy on it is not evidence of "
                  "generalisation to new attacks. This gap is only partly closed. Generalisation to unseen "
                  "attack families or networks is not tested.",
    },
    {
        "title": "4.8 Gap 11: statistical evidence",
        "Gap": "Gopa and Shalini state that experiments used multiple random initialisations, but report no "
               "intervals or run-to-run spread (the error bars in their figures are described as a fixed "
               "±2 %). AL-Essa et al. report mean ± SD over samples from a single trained model.",
        "What we did": "Each seed reruns the whole pipeline: data sample, split, model, record selection and "
                       "candidates. Within a seed, 95 % intervals are percentile cluster bootstraps over "
                       "records (2,000 resamples), because the perturbations of one record are not "
                       "independent. Conditions are compared on matched cells, and we report how many seeds "
                       "have an interval excluding zero.",
        "Result": "Every contrast quoted in Sections 4.1–4.3 has the same sign in all seeds. The tables give "
                  "the seed range and the number of seeds whose interval excludes zero.",
    },
]

NOT_ADDRESSED = [
    "**User study with security analysts** (Gopa & Shalini, limitation 3 and future work 3). Whether analysts "
    "notice or are misled by drifted explanations needs human participants and ethics approval. Our "
    "metrics measure how much an explanation changes, not how much that change matters to a person.",
    "**Gradient-based explanations of deep models** (Gopa & Shalini, future work 4). We use one tree "
    "detector. AL-Essa et al. cover a DNN with Integrated Gradients, but under unconstrained perturbations. "
    "Repeating our dependency-consistent protocol on a neural detector is the natural next step.",
    "**Other datasets** (UNSW-NB15, CICMalMem22, CICIoT2023) and corrected CICIDS2017 re-extractions "
    "(Engelen et al.). Our rules are specific to CICFlowMeter features; other feature extractors need their "
    "own rules.",
    "**Throughput at hundreds of thousands of flows per second and continual learning** (Gopa & Shalini, future "
    "work 5–6). These are deployment questions outside an explanation-robustness study.",
    "**Adversarial training as a defence of explanations** (Gopa & Shalini's main contribution). We do not "
    "retrain the detector, so we make no claim about whether adversarial training stabilises "
    "explanations. Our results suggest such a claim should be tested with per-record metrics and "
    "confidence-preserving, explanation-directed attacks rather than global averages.",
]

CAVEATS = [
    "**Small attack budget.** 6 steps × 16 proposals = 96 queries per run. The measured drop is a lower bound "
    "on what a stronger adversary could achieve, not the worst case.",
    "**Scale.** 90 records (Tuesday, 3 seeds) and 101 records (Wednesday, 2 seeds) per run, fewer than the main "
    "dependency experiment (300 records × 5 seeds). The direction is consistent in every seed, but the "
    "magnitudes are less precise.",
    "**Change-size confound in coupled vs single.** Coupled edits move more features, so the coupled − single "
    "attack difference mixes constraint and edit size. Guided − random is the clean contrast.",
    "**Attacker model.** The nine controllable features and the use of observed training values are our "
    "assumptions. Consistent flows are arithmetically valid, not guaranteed to be producible by a real TCP stack.",
    "**Counterfactual method.** The greedy nearest-neighbour counterfactual is deterministic and simple. "
    "Optimisation-based counterfactual methods (e.g. Wachter et al.) may be more or less stable. "
    "The counterfactual itself is not dependency-checked.",
    "**LIME setting.** 5,000 samples with the default discretisation. More samples would lower its noise "
    "floor, at a cost.",
]


def finalise(mod):
    mod.TEXT_SUMMARY_BULLETS[:] = SUMMARY_BULLETS
    mod.GAP_DETAIL[:] = GAP_DETAIL
    mod.NOT_ADDRESSED[:] = NOT_ADDRESSED
    mod.CAVEATS[:] = CAVEATS
