"""Narrative for studies/make_studies_report.py. Numbers quoted here come from reports/studies/summary."""

TITLE = "New Studies P1–P8: Implementation and Results"
SUBTITLE = ("XAI-IDS project · follow-up studies from 'Open Gaps and Proposed Publications' · CICIDS2017 · "
            "XGBoost · exact TreeSHAP · 30 November 2026")

PROTECTION = (
    "All new work lives in the studies/ package and writes only under reports/studies/ and docs/studies/. "
    "The commit of the main manuscript is tagged publication-v1. publications/manifest.json records the "
    "SHA-256 of 446 files behind the earlier publications (manuscript, gap report, literature documents, the "
    "P2 draft, their code and their results). tests/test_publication_freeze.py fails if any of them changes, "
    "and studies/guard.py refuses any output path outside the study folders or listed in the manifest. "
    "After all runs below, the manifest check reports 0 changed and 0 missing files.")

SUMMARY = [
    "**P1 (realisability):** only 51–64 % of rule-valid coupled flows could come from real packets. The "
    "project's main result holds on realisable flows only (ERS −0.017 Tuesday, −0.056 Wednesday, every seed).",
    "**P2 (model vs input):** the main result comes from the input, not from the detector (finished earlier; "
    "separate draft).",
    "**P3 (defences):** dependency-consistent augmentation is the only training-time defence that helps. "
    "Explanation and input monitors flag perturbed flows in general rather than manipulation. An adaptive "
    "attacker is limited, not stopped. Group-level reporting is not a defence.",
    "**P4 (attacks):** damage keeps growing with the query budget (no plateau at 384). Greedy and evolutionary "
    "search are much stronger than random. Attacks transfer between independently trained detectors almost "
    "without loss. Background fairwashing is weak and detectable here.",
    "**P5 (query validity):** 95–99.9 % of LIME/KernelSHAP queries are impossible flows. Repairing them leaves "
    "LIME's results unchanged but shrinks KernelSHAP's sensitivity to consistent perturbation (tentative).",
    "**P6 (generalisation):** the 32 rules hold on all eight capture days (≤ 0.015 % violations). Mining "
    "rediscovers them but also finds coincidences that fail on other days. The main result appears on four new "
    "days (ERS −0.021 to −0.058, every seed).",
    "**P7 (narrative explanations):** even a perfectly faithful narrative inherits SHAP's instability: the "
    "features it cites change far more under consistent perturbation (Jaccard 0.79–0.89) than under "
    "single-feature perturbation (0.96–0.98). A free local LLM (Qwen2.5-1.5B) is mostly faithful (93 % of cited "
    "features are in the SHAP top-k) but adds instability of its own (0.72 vs 0.87 under coupled perturbation).",
    "**P8 (analyst study):** materials and app built and tested; running it needs ethics approval.",
]

P1_METHOD = [
    ("Question", "Coupled perturbations satisfy the 32 CICFlowMeter rules, but the rules do not involve "
                 "standard deviations. Can a packet sequence produce each perturbed flow?"),
    ("Method", "For packet lengths (forward, backward, flow-wide with the double-counted first packet) and "
               "inter-arrival times (forward, backward, flow) the exact range of achievable sample standard "
               "deviations is computed from count, mean, minimum and maximum. A flow is unrealisable if a block that "
               "was feasible on the original flow becomes infeasible. On 18,304 real Tuesday flows the length "
               "blocks hold for 100 % of flows and every block for 99.0 %, which validates the check. A repair step "
               "moves minimum and maximum where the mean is impossible and clips standard deviations into range "
               "(mode 'coupled_repaired'). Same records, candidates and detector as P2; 3 Tuesday and 2 Wednesday seeds."),
]
P1_FINDINGS = [
    "**A third to a half of rule-valid flows are not realisable.** Only 63.5 % of coupled flows on Tuesday and "
    "50.8 % on Wednesday could come from packets (single-feature: 72.2 % and 63.9 %). Passing the dependency "
    "rules is therefore not enough. Repair makes 99.9–100 % realisable, and the repaired flows still pass the rules.",
    "**The dependency effect holds on realisable flows.** Restricted to packet-realisable candidates, coupled − "
    "single is −0.017 (Tuesday) and −0.056 (Wednesday) in ERS, in every seed; on all label-kept candidates it is "
    "−0.022 and −0.061. Repaired coupled perturbation gives the same direction. The project's main result is not "
    "an artefact of unrealisable inputs.",
]

P2 = ("Completed earlier and frozen: docs/P2_Model_vs_Input_Instability_draft.pdf. The dependency effect is "
      "unchanged by seed averaging, present for Random Forest and a diverse ensemble, and as large on "
      "correlated-group-level SHAP; retraining alone changes explanations substantially (single XGBoost ERS 0.912 "
      "Tuesday, 0.858 Wednesday).")

P3_METHOD = [
    ("Question", "Which defences protect explanations against an explanation-directed attacker who keeps the "
                 "alert unchanged?"),
    ("Defences", "Training-time: a 10-seed averaged XGBoost and an XGBoost trained with dependency-consistent "
                 "augmentation (perturbed copies of half the training flows, label kept). Monitoring: an "
                 "explanation monitor (k-nearest-neighbour atypicality of the normalised SHAP vector among training "
                 "explanations of the same class) and an input monitor (the same in input space), thresholded at a "
                 "5 % false-positive rate on 1,000 clean test flows. Explainer-side: SHAP summed within semantic "
                 "feature groups."),
    ("Attacks", "Random walk, greedy and evolutionary search, 192 queries, dependency-consistent edits of nine "
                "client-controllable features, label kept (and |Δlog-odds| ≤ 0.5). Adaptive attacker: greedy search "
                "that must stay below the explanation monitor's threshold. Group-objective attacker: greedy search on "
                "group-level ERS. Tuesday and Wednesday, 2 seeds each, 15–16 records per seed."),
]
P3_FINDINGS = [
    "**Dependency-consistent augmentation is the only training-time defence that helps.** Against greedy "
    "search (192 queries, label kept) it keeps ERS at 0.859 vs 0.755 for the plain detector on Tuesday, and "
    "0.712 vs 0.585 on Wednesday; evolutionary search is limited the same way. Accuracy is unchanged "
    "(99.7–100 %). Seed averaging does not help (0.769 and 0.589), consistent with P2: the vulnerability comes "
    "from the input, not from model randomness.",
    "**Both monitors separate attacked flows from clean traffic, but mostly because the flows were perturbed.** "
    "ROC-AUC attacked vs clean is 0.95–0.99 for both the explanation and the input monitor. Random-walk flows "
    "(perturbed but not optimised against the explanation) are also flagged (AUC vs clean 0.86–0.96), and "
    "attacked vs random-walk flows are separated only moderately (AUC 0.63–0.86). The explanation monitor is "
    "no better than the input monitor at this, so the monitors detect unusual flows, not explanation "
    "manipulation as such.",
    "**An adaptive attacker who stays below the monitor's 5 % false-positive threshold is limited, not "
    "stopped.** Greedy search under that constraint still lowers ERS to 0.915 (Tuesday) and 0.683 (Wednesday) "
    "against the plain detector. Augmentation plus the monitor keeps 0.927 and 0.799, the best combination "
    "measured.",
    "**Reporting explanations at group level is not a defence.** After standard attacks, group-level ERS is about "
    "the same as feature-level ERS (0.764 vs 0.755 on Tuesday). An attacker who targets the group level "
    "directly lowers it to 0.753 (Tuesday) and 0.557 (Wednesday).",
]

P4_METHOD = [
    ("Question", "How much can an attacker change an explanation at a given query budget, does the choice of "
                 "search matter, do attacks transfer between detectors, and can the explanation be manipulated "
                 "without touching the input?"),
    ("Method", "Four search policies (random walk, greedy, evolutionary, multi-edit random restarts) at 48, 96, "
               "192 and 384 queries, dependency-consistent edits, label kept or |Δlog-odds| ≤ 0.5, single XGBoost. "
               "Transfer: greedy search on a surrogate (XGBoost with another seed; Random Forest), evaluated on the "
               "target. Fairwashing (after Laberge et al. 2022 / Mia & Pritom 2025): choose the 100-flow background of "
               "interventional TreeSHAP from a pool of 400 training flows to shrink the global importance of the top "
               "feature; detection by a KS test on model outputs."),
]
P4_FINDINGS = [
    "**Explanation damage keeps growing with the budget** (Figure 1). With only the label kept, greedy "
    "search lowers ERS from 0.817 (48 queries) to 0.723 (384) on Tuesday and from 0.670 to 0.571 on "
    "Wednesday, with no plateau by 384 queries. The 96-query budget used in the gap report understates the "
    "worst case.",
    "**The search policy matters.** Greedy and evolutionary search are strongest and close to each other "
    "(ERS 0.766 and 0.770 on Tuesday, 0.586 and 0.598 on Wednesday at 192 queries). Multi-edit random restarts "
    "are weaker (0.805, 0.661) and the random walk is far behind (0.892, 0.753). Studies that use a weak search "
    "report too much robustness, consistent with Rajhans & Khawarey (2026).",
    "**Keeping the confidence is the strongest constraint.** With |Δlog-odds| ≤ 0.5, greedy search at 384 "
    "queries reaches only ERS 0.890 (Tuesday) and 0.769 (Wednesday). On Tuesday the top-ranked feature "
    "(destination port) never changes. On Wednesday greedy search changes it for 30 % of records with only the "
    "label kept, and for 8 % under the confidence constraint.",
    "**Attacks transfer between independently trained detectors.** Explanations attacked on an XGBoost trained "
    "with another seed lose almost as much similarity on the target (ERS 0.775 Tuesday, 0.594 Wednesday) as "
    "attacks run on the target itself (0.766, 0.586 at the same budget). The target's label is kept in 100 % "
    "and 93.6 % of cases. Random Forest surrogates transfer less (0.828, 0.684). An attacker does not need the "
    "deployed model, only one trained on similar data.",
    "**Fairwashing the SHAP background is weak and detectable on this detector.** Choosing the background to "
    "shrink the destination port's global importance reduces it only to 70–91 %. It stays ranked first and "
    "the global top-5 is unchanged in every seed. A KS test on the model's outputs flags the chosen background "
    "in every seed (p ≤ 0.024) but not random backgrounds (p 0.08–0.47). The selection works by shifting the "
    "background's class mix (attack share 0.07–0.69 vs 0.43–0.57).",
]

P5_METHOD = [
    ("Question", "LIME and KernelSHAP query the model on synthetic points. Does making those queries valid flows "
                 "change explanation robustness, and does it interact with valid inputs?"),
    ("Method", "2 × 2 per explainer: inputs single vs coupled; queries standard vs repaired (each query projected "
               "onto CICFlowMeter-consistent, realisable flows before the model sees it, after El-Mahmoud et al. 2026). "
               "The projection leaves 96.8 % of real flows unchanged and makes 98.4 % of LIME-style hybrids rule-valid "
               "and 99.2 % realisable. Measures: share of rule-breaking queries, ERS original vs perturbed (same "
               "random seed), noise floor (new seed, same input), cosine agreement with exact TreeSHAP."),
]
P5_FINDINGS = [
    "**Explainers query the detector almost only on impossible flows.** 99.9 % of standard LIME queries and "
    "95 % of KernelSHAP queries break at least one CICFlowMeter rule. Query repair reduces this to 1–2 % (LIME) "
    "and 1–4 % (KernelSHAP).",
    "**For LIME, query validity does not change the dependency effect.** Coupled − single is −0.037 (standard) "
    "and −0.038 (repaired) on Tuesday, −0.045 and −0.043 on Wednesday. LIME's own noise dominates: two runs on "
    "the same flow agree only at ERS 0.54–0.68, and its agreement with exact TreeSHAP is low (cosine 0.31–0.47).",
    "**For KernelSHAP, valid queries shrink the dependency effect.** Coupled − single falls from −0.039 to −0.011 "
    "(Tuesday) and from −0.129 to −0.031 (Wednesday). Part of KernelSHAP's sensitivity to consistent "
    "perturbation therefore comes from querying the model at invalid hybrids of the perturbed flow. Repaired "
    "KernelSHAP is also noisier (noise floor 0.83–0.86 vs 0.85–0.95) and agrees less with TreeSHAP, so this "
    "result is tentative (Tuesday: one of two seeds' intervals excludes zero; Wednesday: one seed).",
    "**The two kinds of validity interact.** Input validity matters whatever the explainer. Query validity "
    "matters for KernelSHAP but not for LIME. Studies that fix one without the other (El-Mahmoud et al. 2026 "
    "fix queries; this project fixes inputs) can reach different conclusions about the same detector.",
]

P6_METHOD = [
    ("Question", "Do the hand-written rules, rules mined from data, and the dependency effect hold on capture days "
                 "not used so far?"),
    ("Method", "Violation rate of each of the 32 rules on a 100,000-flow sample of all eight CICIDS2017 days. Rule "
               "mining on Tuesday (pairwise orderings and products a·b = c holding in ≥ 99.95 % of active flows), "
               "evaluated on every day. The P1 measurements (realisability and the dependency effect) repeated on "
               "Thursday web attacks, Friday DDoS, Friday PortScan and Friday bot traffic (2 seeds each; attack "
               "classes capped at 6,000 unique flows)."),
]
P6_FINDINGS = [
    "**The hand-written rules transfer.** On all eight days the largest violation of any rule is ≤ 0.015 % of "
    "flows, including the four days never used to design the rules (Monday, Thursday infiltration, Friday "
    "morning, Friday PortScan).",
    "**Mining rediscovers the rules but also finds coincidences.** 308 rules mined on Tuesday (305 orderings, "
    "3 products) include all eight checked hand-written identities (per-direction mean × count = bytes, "
    "std² = variance, min ≤ mean ≤ max, act_data_pkt_fwd ≤ packets). Four mined orderings fail on Wednesday "
    "(up to 8.1 % of flows) and nine on Thursday infiltration (≤ 0.2 %). They compare unrelated units, for "
    "example FIN-flag count ≤ forward packets per second. Rules derived from feature definitions are more "
    "reliable than purely mined ones.",
    "**The dependency effect generalises.** On the four new days coupled − single is negative in every seed: "
    "−0.048 (web attacks), −0.042 (DDoS), −0.058 (PortScan), −0.021 (bot) on all candidates, and −0.013, −0.011, "
    "−0.052, −0.018 on realisable candidates. Only 47–54 % of coupled flows are realisable on these days.",
]

P7 = [
    ("Status", "Run. The template baseline ran on all four seeds (Tuesday and Wednesday). A real language model ran "
               "free on this machine: Qwen2.5-1.5B-Instruct (Apache-2.0, open weights, greedy decoding so narratives "
               "are reproducible) on a Tuesday subset of 9 flows and 53 label-kept perturbations, about one minute per "
               "narrative on the CPU. The Claude narrator (claude-opus-5-5) is implemented but not run, because it needs "
               "a paid API key."),
    ("Design", "Narrators turn a flow's exact TreeSHAP attributions into a 3–5 sentence explanation. Scoring "
               "reads what an analyst reads: which feature names the text cites. Faithfulness is the share of "
               "cited features in the SHAP top-k and whether the top feature is cited first. Stability is the "
               "Jaccard overlap of cited features for a flow and its perturbed version. The Claude narrator uses "
               "claude-opus-5-5 at low effort with the server-side refusal fallback enabled; it runs only with "
               "--run-llm and stops at --max-calls."),
    ("Baseline result", "The template narrator is faithful by construction (1.0 in every seed), so its "
                        "instability is the instability a perfectly faithful narrative inherits from SHAP (Table 12). "
                        "Under single perturbation the set of cited features stays almost the same (Jaccard "
                        "0.96–0.98). Under coupled perturbation it changes noticeably (0.79–0.89), and on Wednesday the "
                        "first feature named changes for 8–13 % of flows."),
    ("LLM result", "On the same subset, the local LLM is mostly faithful: 93 % of the features it cites are in the SHAP "
                   "top-k, and it always names the top feature first. But it adds instability of its own on top of "
                   "SHAP's. Its cited-feature stability is 0.845 under single perturbation (template 0.926) and 0.719 under "
                   "coupled perturbation (template 0.867), and the gap is largest under realistic, dependency-consistent "
                   "changes. A narrative layer therefore amplifies explanation drift rather than smoothing it. Whether a "
                   "larger model such as Claude does better remains open; the code is ready (--run-llm)."),
    ("To run", "pip install anthropic; ant auth login (or set ANTHROPIC_API_KEY); "
               "python -m studies.run_p7_llm --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed 42 "
               "--records-per-class 10 --out reports/studies/p7_llm/tuesday/seed_42 --run-llm --max-calls 220 "
               "(209 calls)."),
]

P8 = [
    ("Status", "Materials built and tested; no participants (requires ethics approval and informed consent)."),
    ("Materials", "studies/p8_build_study.py built 24 trials from Tuesday flows (BENIGN, FTP-Patator, "
                  "SSH-Patator). Each trial has the alert, key flow features, the true explanation and a "
                  "manipulated one from a label- and confidence-preserving, dependency-consistent attack (mean "
                  "ERS 0.911 to the truth). studies/analyst_study_app.py randomises trial order and condition (no "
                  "explanation / true / manipulated) per participant and logs decision, confidence and time. A "
                  "headless test ran consent, trial, submission and logging."),
    ("Analysis plan", "Decision accuracy and confidence by condition (mixed-effects logistic regression with "
                      "participant and trial random effects); main contrast true vs manipulated explanation."),
]

LIMITATIONS = [
    "Realisability (P1) is a necessary condition computed analytically. Replaying packets through the Java "
    "CICFlowMeter on raw PCAPs would be the stronger test and was not done (no PCAPs or CICFlowMeter installed).",
    "P3/P4 were rerun at reduced size after an interruption: 2 seeds per day; P4 30–31 records per seed (16 for "
    "Wednesday seed 7), P3 15–16 records per seed. Attack budgets are at most 384 queries.",
    "P5 uses small explainer sample sizes (LIME 1,000, KernelSHAP 200 with a 10-centroid background) and few "
    "records, so its noise floors are high and its intervals wide.",
    "P7's LLM comparison uses a small local model on one seed and 62 narratives; the Claude narrator (paid API) and "
    "P8 (needs ethics approval and participants) are implemented but not run.",
    "All data are CICIDS2017 CSVs; generality beyond CICFlowMeter features is untested.",
]

REPRO = [
    "python -m studies.guard check",
    "python -m pytest -q",
    "bash studies/p1_launch.sh; bash studies/chain_launch.sh; bash studies/rerun_launch.sh",
    "python -m studies.summarize_studies",
    "python -m studies.make_studies_report",
]
