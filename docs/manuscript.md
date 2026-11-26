# Dependency-Consistent Perturbations and Confidence Tolerances in Local SHAP Robustness Evaluation for Flow-Based Intrusion Detection

*Draft manuscript — generated from the experiment outputs in this repository. Every number below is
reproducible with the commands in Appendix A. Research-question numbering is reconstructed from the
project's working notes and should be aligned with the research plan before submission.*

---

## Abstract

Local explanation robustness is commonly measured by perturbing one input feature, keeping the predicted
label, and comparing SHAP attributions before and after. For flow-based network intrusion detection this
protocol has two weaknesses: flow features are arithmetically coupled (rates, means and extremes are
derived from counts, byte totals and durations), so single-feature perturbations produce flows that a flow
meter could never emit; and "label kept" says little about how far the model's confidence moved. We
evaluate both choices in a controlled, matched design on CICIDS2017 (Tuesday: FTP- and SSH-Patator) with
an XGBoost detector and exact TreeSHAP. We encode 31 CICFlowMeter feature relationships, each verified on
1.53 M flows from four capture days, and build a coupled perturbation that changes a root quantity and
recomputes every derived feature. Comparing the same candidate values under both protocols on matched
(record, feature) cells, dependency-consistent perturbation lowers measured explanation similarity in all
five independent pipeline seeds (ERS −0.024 [seed range −0.029, −0.020]; top-5 overlap −0.059
[−0.068, −0.056]). About two thirds of the ERS gap remains after standardising for the size of the input
change. Confidence tolerances on the probability scale (|ΔP| ≤ 0.01–0.05) are nearly inert because the
detector's probabilities saturate; tolerances on the log-odds scale raise similarity but discard 8–24 % of
(record, feature) cells and are partly tautological, because SHAP additivity bounds the log-odds change by
the L1 change of the explanation. Exact TreeSHAP has a repeatability noise floor of zero. We also report a
negative finding about the data: brute-force attack flows in CICIDS2017 are near-duplicates of each other
across the whole attack episode, so neither a random nor a temporal split yields test flows that are far
from training flows. The direction of every main effect is reproduced under a blocked temporal split
(3 seeds) and on a second capture day with five DoS attack classes (Wednesday, 2 seeds), where the
dependency effect is roughly three times larger (ERS −0.066, size-adjusted −0.045) and cosine similarity,
inert on Tuesday, also drops.

---

## 1. Introduction

Explanations of intrusion-detection alerts are only useful to an analyst if they do not change
arbitrarily under small, plausible changes to the flow. A common way to quantify this is a local
robustness test: perturb a feature of a correctly classified record, keep the perturbation only if the
predicted label is unchanged, and measure how similar the new attribution vector is to the original.

Two design choices in that protocol are usually left implicit:

1. **Validity of the perturbed input.** Flow features produced by CICFlowMeter are not independent. A
   flow's *Flow Bytes/s* is its byte total divided by its duration; *Packet Length Mean* is a function of
   per-direction byte totals and packet counts; the maximum forward packet length bounds the forward mean.
   Perturbing one such feature alone yields a flow that violates these identities. If explanation
   similarity is then measured on impossible inputs, the robustness estimate describes a region of input
   space the detector never sees in operation.
2. **What counts as "the same prediction".** Keeping the label is a coarse criterion for a detector whose
   scores cluster near 0 and 1. Restricting to perturbations that keep the *confidence* within a tolerance
   is an obvious refinement, but the tolerance's scale (probability vs. log-odds) and its interaction with
   the explanation itself are rarely examined.

The first choice was recently named as an open problem. AL-Essa et al. (2026) measured SHAP, DALEX and
Integrated Gradients drift under FGSM/PGD attacks on CICIDS2017 and CICMalMem22. They note that their
perturbations "are constrained by the ℓ∞ budget and the marginal scaled feature range, but not by the
joint semantics of the underlying domain". They list as future work that "the perturbation model should
be extended with domain constraints that preserve feature validity and the dependencies among derived
flow ... statistics". They also leave the KernelSHAP sampling noise floor unquantified. This paper takes
up the dependency question for prediction-preserving perturbations (Sections 3.2–3.3, 4.2) and measures
the explainer noise floor directly (Section 4.1).

This paper does not propose a new robustness score. It contributes a controlled comparison of these two
choices, with matched candidates, explicit eligibility denominators, record-level uncertainty, and an
explicit check of how much of each effect is explained by the size of the input change.

**Research questions.**

- **RQ1 (dependency checks).** Does replacing single-feature perturbation with basic checks by
  dependency-consistent perturbation with enhanced checks change measured explanation robustness?
- **RQ2 (confidence tolerance).** How do confidence tolerances, on the probability and log-odds scales,
  change measured robustness and the share of the data the measurement can describe?
- **RQ3 (where).** Which feature groups and traffic classes drive the differences?
- **RQ4 (generalisation of the finding).** Do the findings hold across pipeline seeds, under a temporal
  split, and on a second capture day with different attacks?
- **RQ5 (noise floor).** How much observed explanation change is explainer estimation noise?

---

## 2. Related work

*Scope note: arXiv 2608.10349 was read in full. The other works were checked from abstracts and search
excerpts only, so novelty claims must be re-checked against their full texts before submission.*

**Explanation robustness.** Alvarez-Melis and Jaakkola (2018) framed explanation robustness as local
Lipschitz stability and showed that LIME and SHAP can be unstable. Ghorbani, Abid and Zou (AAAI 2019)
showed that attributions of neural networks can be changed substantially by perturbations that keep the
prediction, and introduced the top-k intersection metric we use as one of three similarity measures. Later
work has criticised top-k intersection for over-penalising small local shifts (Kamath et al., AAAI 2024), which is
one reason we report it alongside an L1-based and a cosine measure rather than alone.

**Explanation stability in intrusion detection.** Several recent studies examine the stability of SHAP
explanations for IDS models:

- Munilla and Khammas (2026) evaluate SHAP and LIME robustness under DeepFool adversarial perturbations
  for IoT IDS.
- Bouke et al. (2026) report Spearman correlations of 0.84–0.94 between global SHAP rankings across
  cross-validation folds on four benchmarks, including CICIDS2017.
- Hermosilla, Berríos and Allende-Cid (2025) compare the stability and coherence of SHAP and LIME
  explanations for XGBoost and TabNet on UNSW-NB15.
- Ismail, Ahmed and Begum report a stability analysis of explanations for hybrid detectors under
  zero-day conditions.

None of these perturbs flows under dependency constraints.

AL-Essa et al. (2026) measure attribution drift under classifier-directed FGSM and PGD attacks on deep
networks, using top-k overlap, cosine and L1 metrics. They report drift separately for adversarial inputs
whose label is preserved and for those whose label flips. On CICIDS2017 with label preserved, they report
top-5 overlap falling from 0.91 to 0.60 as the PGD budget grows (Integrated Gradients, their Table 8). Their perturbations are adversarial, scaled to [0, 1]
and not dependency-constrained, and SHAP is estimated with KernelExplainer. Ours are random,
non-adversarial and dependency-consistent, and are explained with exact TreeSHAP on XGBoost. The two
sets of numbers are therefore not directly comparable. Their remaining future-work items are not
addressed here: explanation-directed attacks that preserve label and confidence, and other explanation
paradigms.

The closest study we found is Tolay (2026, arXiv 2608.10349, read in full). On CICIoT2023 it measures
TreeSHAP stability for Decision Tree, Random Forest and XGBoost under "semantically constrained",
prediction-preserving perturbations. Its design shares several elements with ours: 100 base observations,
ten candidates each, acceptance only if the predicted class is unchanged and |Δp(attack)| ≤ 0.05, top-5
Jaccard, cosine and normalised-L1 metrics, and a bootstrap over base observations rather than over
perturbation pairs. These elements are therefore not contributions of the present paper. The designs
differ as follows. Tolay adds Gaussian noise (σ = 0.01·IQR) to nine continuous traffic statistics
independently, with clipping and non-negativity as the only constraints; derived features are not
recomputed and inter-feature identities are not checked. It also uses a single probability tolerance,
whereas we profile probability and log-odds tolerances. Tolay reports that XGBoost had the lowest top-5
stability of the three models (mean pair-level Jaccard 0.78), which agrees in direction with our levels. On our data, probability tolerances of this size remove
almost no label-preserving candidates, because P(attack) is saturated (Section 4.3). Whether the same
holds on CICIoT2023 is untested.

To our knowledge from these sources, no study compares robustness with and without enforcing the
arithmetic consistency of the perturbed flow, which is the focus here. This is a hedged statement, not an
established gap.

**Constraint-aware perturbation of network flows.** The adversarial-examples literature has established
that network-flow features obey domain constraints and that ignoring them overstates vulnerability: e.g.
Sheatsley et al. (2022) on adversarial examples in constrained domains, Vitorino, Oliveira and Praça (2022)
on adaptive perturbation patterns for realistic adversarial learning, and Grini et al. (2025) on
constrained network attacks with dependency validation, who report large drops in attack success once
constraints are enforced.
Our dependency rules and coupled perturbation follow the same idea; the difference is the target quantity
(explanation similarity under label-preserving perturbation, not attack success).

**CICIDS2017 data quality.** Engelen, Rimmer and Joosen (2021) documented errors in CICIDS2017's attack
generation, CICFlowMeter feature extraction and labelling, and released a corrected tool and dataset; Liu
et al. (2022) and Lanvin et al. (2023) report further issues. We use the original MachineLearningCVE CSVs;
our rule validation (Section 3.2) found the relationships we rely on hold in ≥ 99.98 % of flows, and one of
them encodes an extraction quirk (Section 3.2, rule S15).

**Metric.** The explanation robustness score (ERS) used here is one minus a normalised symmetric L1
distance; for non-negative vectors it equals Bray–Curtis similarity (Bray and Curtis, 1957). It is not a
contribution of this work.

---

## 3. Method

### 3.1 Data and detector

- **Data.** CICIDS2017 (Sharafaldin, Lashkari and Ghorbani, 2018), Tuesday CSV (445,909 flows). Exact duplicate rows are removed first; all unique
  attack flows are kept (FTP-Patator 5,933, SSH-Patator 3,219) and BENIGN is sampled 1:1 (9,152). No
  feature vector appears under two labels. Class balance is altered on purpose; detector metrics are not
  deployment estimates.
- **Preprocessing.** Duplicate-column detection and imputation are fitted on the training partition only
  and applied unchanged to the test partition.
- **Detector.** XGBoost (Chen and Guestrin, 2016) binary classifier (BENIGN vs. attack); held-out accuracy 99.97–100 % across seeds.
- **Explainer.** Exact TreeSHAP (Lundberg and Lee, 2017; Lundberg et al., 2020) on the raw margin (log-odds), so attributions satisfy
  margin = E + Σφ. A stale expected value in SHAP 0.53 (reported as logit(base_score) until the first
  call) was found and corrected by a warm-up call; tests verify additivity.

### 3.2 Feature-dependency rules

31 rules encode CICFlowMeter relationships between counts, sizes, timings and rates (e.g. per-direction
mean = bytes / packets within tolerance; min ≤ mean ≤ max; Flow Bytes/s = bytes / duration; IAT and
duration bounds; Down/Up ratio = ⌊B/F⌋; port and window domains). Each rule was validated on Tuesday,
Wednesday, Thursday-WebAttacks and Friday-DDoS (1.53 M flows); every kept rule fails in at most 0.02 % of
flows, almost all BENIGN. Two data-specific findings shaped the rules:

- Values ≥ 10⁷ are stored with about three significant figures, so comparisons on them use a 0.6 %
  relative tolerance.
- CICFlowMeter counts the first forward packet twice in the overall packet-length mean (rule S15:
  PMEAN·(N+1) − bytes is an integer within [FwdMin, FwdMax]). The naïve identity PMEAN = bytes/N fails in
  72 % of flows and is not used.

Rules are applied **differentially**: a candidate is rejected only for violations it *introduces*;
violations already present in the original record are logged, not counted.

### 3.3 Perturbation protocols

For each selected test record and each of 12 features (Flow Duration, Flow IAT Mean, Fwd IAT Total, Total
Length of Fwd Packets, Fwd Packet Length Max, Packet Length Mean, Flow Bytes/s, Flow Packets/s, Total Fwd
Packets, Total Backward Packets, Destination Port, Init_Win_bytes_forward), 10 candidate values are drawn
from values observed in training data. The **same candidate values** are applied under two protocols:

- **Single (E1/E3).** Only the target feature is set; basic per-feature checks (type, domain, range).
- **Coupled (E2/E4).** The target value is realised by changing a root quantity (packet counts, byte
  totals, extremes, duration) and recomputing every derived feature; the enhanced dependency rules must
  then pass. If the value cannot be realised consistently, the candidate is marked infeasible and rejected.
  A property test checks that every feasible coupled flow satisfies all rules.

Coupled perturbation raises the share of candidates passing the enhanced rules from ≈ 0 % to 73–95 % for
rate and count features, and from 19 % → 84 % (size) and 57 % → 90 % (timing).

### 3.4 Conditions

| | Perturbation | Checks | Confidence filter |
|---|---|---|---|
| E1 | single | basic | label kept |
| E2 | coupled | enhanced | label kept |
| E3 | single | basic | label kept and \|ΔP(attack)\| ≤ t (t = 0.01, 0.02, 0.05) or \|Δlog-odds\| ≤ t (t = 0.1, 0.25, 0.5) |
| E4 | coupled | enhanced | as E3 |

Log-odds tolerances were added because P(attack) saturates for this detector: probability tolerances
admit 98.5–100 % of label-kept candidates.

### 3.5 Similarity metrics

For original and perturbed attribution vectors a, b: **ERS** = 1 − ‖a − b‖₁ / (‖a‖₁ + ‖b‖₁);
**cosine similarity**; **top-5 overlap** = |top₅(a) ∩ top₅(b)| / 5 on |φ|, zeros excluded, ties at rank 5
flagged (none occurred in the reported runs).

### 3.6 Statistical design

- **Unit.** Metrics are averaged within each (record, feature) cell over eligible candidates; summaries
  average cells. 95 % intervals are percentile cluster bootstraps (2,000 resamples) over **records**.
- **Coverage.** Every summary reports how many cells have at least one eligible candidate; a condition
  that describes fewer cells is not credited with higher robustness without that denominator.
- **Matched comparisons.** Differences between conditions use only cells eligible under both, so they
  cannot arise from describing different records or features; unpaired means are reported alongside.
- **Change-size control.** Coupled candidates move the input further (median L1 change in training-std
  units: 1.1 vs 0.38). Candidates of both protocols are pooled and cut into five quantile bins of input
  change; the size-adjusted difference is the bin-share-weighted mean of within-bin differences (direct
  standardisation), with the same record bootstrap.
- **Seeds.** Each seed is a full pipeline rerun: BENIGN sample, split, model, record selection and
  candidates. Seeds are not pooled into one interval (they share the attack flows); we report each seed's
  estimate and CI and count seeds that agree in sign.
- **Scale of the main run.** 5 seeds × 300 records (100 per class) × 12 features × 10 candidates × 2
  protocols = 72,000 candidates per seed.

---

## 4. Results

### 4.1 RQ5 — the noise floor is zero

Explaining the same inputs repeatedly, inside a batch, as float32, and with a freshly built explainer gave
identical attributions (max |Δ| = 0 for repeat and rebuilt paths, < 10⁻⁹ for batch). Every non-zero
explanation change reported below is therefore caused by the input change, not by explainer noise. This
holds for exact TreeSHAP only; sampling-based explainers would need their own floor.

### 4.2 RQ1 — dependency-consistent perturbation lowers measured robustness

**Table 1. Label-kept conditions, Tuesday, random split (mean over 5 seeds [min, max]).**

| Condition | ERS | Top-5 overlap | Cosine | Cells covered |
|---|---|---|---|---|
| E1 single, basic | 0.9865 [0.9826, 0.9888] | 0.9708 [0.9661, 0.9749] | 0.9963 [0.9918, 0.9981] | 94.5 % |
| E2 coupled, enhanced | 0.9623 [0.9583, 0.9673] | 0.9115 [0.9042, 0.9190] | 0.9940 [0.9894, 0.9961] | 92.7 % |

**Table 2. E2 − E1 (mean over seeds [min, max]; seeds whose 95 % CI excludes 0).**

| Estimate | ERS | Top-5 overlap | Cosine |
|---|---|---|---|
| Matched cells | −0.0241 [−0.0290, −0.0200]; 5/5 | −0.0591 [−0.0680, −0.0556]; 5/5 | −0.0023 [−0.0030, −0.0017]; 5/5 |
| Size-adjusted | −0.0163 [−0.0191, −0.0139]; 5/5 | −0.0421 [−0.0477, −0.0376]; 5/5 | −0.0003 [−0.0008, +0.0005]; 3/5 |

Dependency-consistent perturbation makes explanations look less stable, in every seed and for every
metric. Roughly a third of the ERS gap (and of the top-5 gap) is explained by coupled candidates changing
the input more; the rest persists at matched change size. In the smallest change-size bin the protocols
agree; the gap opens from the second bin onward and is largest for the largest changes (Figure 2).

Cosine similarity barely responds: attribution vectors for these flows are dominated by a few features,
so their *direction* is stable while magnitudes and the identity of lower-ranked features shift. After
size adjustment the cosine difference is indistinguishable from zero in two of five seeds. This is
dataset-specific: on Wednesday's DoS traffic cosine drops as much as the other metrics (Section 4.5).
Which metric is reported therefore changes the conclusion's strength, which argues for reporting more
than one.

*Figure 1:* `reports/phase7/summary/seeds_forest.png` — per-seed E2 − E1 with CIs.
*Figure 2:* `reports/phase7/seed_42/figures/change_size_ers.png` — ERS by input-change bin.

### 4.3 RQ2 — confidence tolerances: one scale is inert, the other is partly circular

**Table 3. Effect of the confidence filter on matched cells (ERS; mean over seeds [min, max]).**

| Filter | E3 − E1 | E4 − E2 | Coverage E3 / E4 |
|---|---|---|---|
| \|ΔP\| ≤ 0.01 | +0.0007 [0.0002, 0.0022] | +0.0017 [0.0003, 0.0043] | 94.4 % / 92.3 % |
| \|ΔP\| ≤ 0.05 | +0.0002 [0.0001, 0.0004] | +0.0006 [0.0001, 0.0014] | 94.5 % / 92.6 % |
| \|Δlog-odds\| ≤ 0.5 | +0.0057 [0.0042, 0.0073] | +0.0171 [0.0137, 0.0204] | 93.0 % / 86.2 % |
| \|Δlog-odds\| ≤ 0.25 | +0.0066 [0.0052, 0.0084] | +0.0190 [0.0163, 0.0225] | 90.6 % / 82.1 % |
| \|Δlog-odds\| ≤ 0.1 | +0.0073 [0.0054, 0.0097] | +0.0210 [0.0176, 0.0250] | 87.6 % / 76.9 % |

- **Probability scale.** Effects are positive in every seed but at most 0.002 in ERS, because almost every
  label-kept candidate already keeps P(attack) within 0.01 of its original (saturated) value.
- **Log-odds scale.** Tighter tolerances raise similarity, three times more for coupled than for single
  perturbation, so E4 recovers most of the E2 − E1 gap: at t = 0.1 the size-adjusted E4 − E3 difference
  shrinks to −0.0041 (5/5 seeds < 0). The price is coverage: E4 at t = 0.1 describes 77 % of cells versus
  93 % for E2.
- **Circularity.** By SHAP additivity Δmargin = ΣΔφ, so |Δlog-odds| ≤ ‖Δφ‖₁. A log-odds filter is
  therefore partly a filter on the explanation change itself, and part of its "improvement" is by
  construction. Empirically the link is strong: across 50,901 label-kept candidates (seed 42), the
  Spearman correlation between |Δlog-odds| and the L1 explanation distance is 0.81 (and −0.81 with ERS);
  the median ratio |Δlog-odds| / ‖Δφ‖₁ is 0.44, and 27 % of candidates lie within 10 % of the bound (the
  maximum, 1.00003, exceeds 1 only by float32 round-off in the booster's margin). We report the log-odds results as a description of
  which perturbations remain, not as evidence that confident predictions have more robust explanations.

### 4.4 RQ3 — where the differences come from

**Table 4. ERS and top-5 overlap by feature group, label kept (mean over 5 seeds).**

| Group | ERS E1 → E2 | Top-5 E1 → E2 | Coverage E1 / E2 |
|---|---|---|---|
| size | 0.9935 → 0.9545 | 0.9882 → 0.8978 | 100 % / 100 % |
| rate | 0.9926 → 0.9629 | 0.9777 → 0.9047 | 100 % / 94.6 % |
| count | 0.9618 → 0.9323 | 0.9266 → 0.8512 | 100 % / 100 % |
| timing | 0.9951 → 0.9831 | 0.9880 → 0.9545 | 100 % / 96.5 % |
| window | 0.9741 → 0.9741 | 0.9323 → 0.9323 | 99.9 % |
| port | 0.9945 → 0.9945 | 0.9983 → 0.9983 | 34.3 % |

Size and rate features show the largest drops: under single perturbation they change alone, while under
coupled perturbation their root quantities move several derived features at once. Window and port features
have no dependent features and are identical under both protocols, a built-in sanity check. Only 34 % of
Destination Port cells have any label-kept candidate: changing the port of an attack flow almost always
flips the prediction, consistent with the detector relying on ports 21/22 for these attacks.

By class (ERS E1 → E2): BENIGN 0.9896 → 0.9734, FTP-Patator 0.9829 → 0.9520, SSH-Patator
0.9867 → 0.9611. The attack classes are affected most.

### 4.5 RQ4 — robustness of the finding

- **Across seeds.** All E1-vs-E2 and confidence-filter effects in Tables 2–3 have the same sign in all five
  seeds; between-seed SD of the matched ERS difference is 0.0036.
**Table 5. E2 − E1 across settings (mean over seeds [min, max]; seeds whose 95 % CI excludes 0).**

| Setting (seeds) | Accuracy | ERS, matched | ERS, size-adjusted | Top-5, matched | Cosine, matched | Cosine, size-adj. |
|---|---|---|---|---|---|---|
| Tuesday, random (5) | 99.97–100 % | −0.0241 [−0.0290, −0.0200]; 5/5 | −0.0163; 5/5 | −0.0591; 5/5 | −0.0023; 5/5 | −0.0003; 3/5 |
| Tuesday, temporal (3) | 99.62–99.95 % | −0.0215 [−0.0231, −0.0187]; 3/3 | −0.0125; 3/3 | −0.0513; 3/3 | −0.0018; 3/3 | +0.0002; 2/3 > 0 |
| Wednesday, temporal (2) | 99.71–99.89 % | −0.0661 [−0.0665, −0.0658]; 2/2 | −0.0445; 2/2 | −0.0670; 2/2 | −0.0484; 2/2 | −0.0334; 2/2 |

- **Across seeds.** All E1-vs-E2 and confidence-filter effects in Tables 2–3 have the same sign in all five
  seeds; between-seed SD of the matched ERS difference is 0.0036.
- **Temporal split (Tuesday).** Each class is split in file order (earliest 75 % train, 5 % purged, latest
  20 % test). The dependency effect is slightly smaller but of the same sign in every seed and metric
  except size-adjusted cosine, which is indistinguishable from zero as on the random split. Confidence
  effects are unchanged in sign and similar in size (log-odds t = 0.1: E3 − E1 +0.0097, E4 − E2 +0.0212).
- **Second day (Wednesday; DoS Hulk, GoldenEye, slowloris, Slowhttptest, Heartbleed).** Unique flows per
  attack class are capped at 6,000 for run time (the day has 172,849 unique DoS Hulk flows); temporal split
  as above; 50 records per class. Robustness is lower overall (E1 ERS 0.959 vs 0.987) and the dependency
  effect is about three times larger, survives size adjustment (−0.045), and now also appears in cosine
  similarity (−0.033 size-adjusted): for DoS flows, consistent perturbation changes the direction of the
  attribution vector, not only its magnitudes. The slow-rate attacks are affected most (ERS E1 → E2, seed 42:
  slowloris 0.955 → 0.871, Slowhttptest 0.955 → 0.876; Hulk 0.961 → 0.906; GoldenEye 0.965 → 0.914). The
  probability filter is less inert than on Tuesday (E4 − E2 at |ΔP| ≤ 0.01: +0.012) but still far weaker
  than the log-odds filter (+0.060 at t = 0.1, which keeps only 60 % of cells). Heartbleed has a single
  eligible test record and supports no conclusion on its own.

The full per-condition tables for all settings are in `reports/paper_tables/tables.md`.

---

## 5. Data finding: near-duplicate attack flows

For each test record we computed the distance (robust-scaled features) to its nearest training record.

| Split | FTP test flows within 0.01 of a train flow | 1-NN accuracy | XGBoost accuracy |
|---|---|---|---|
| Random, stratified | 69.9 % | 99.70 % | 99.97 % |
| Temporal, 5 % purge gap | 67.5 % | 99.15 % | 99.95 % |
| Temporal, 20 % purge gap | 71.9 % | 95.85 % | 99.92 % |

(Median train-to-train nearest-neighbour distance: 0.015–0.021.) Splitting each class in time, with a purge
gap at the boundary, barely changes how close attack test flows are to training flows: brute-force tools
emit near-identical flows throughout the episode. Within-day detection of these attacks is close to a
lookup task under any split, so high accuracy on them should not be read as evidence of generalisation.
This does not invalidate the robustness comparison — which is about attribution change around a fixed,
correctly classified record — but it limits what the detector itself demonstrates.

---

## 6. Threats to validity and limitations

1. **One detector, one explainer.** XGBoost with exact TreeSHAP only. The zero noise floor does not carry
   over to sampling-based explainers, and coupling effects may differ for neural detectors.
2. **Rule coverage.** 31 rules cover the relationships among the perturbed features and their dependents;
   features outside them (flags, bulk, header and idle statistics) are not constrained. Coupled flows are
   arithmetically consistent, not guaranteed to be producible by a real protocol stack.
3. **Candidate distribution.** Candidates are drawn from observed training values per feature; other
   proposal distributions (e.g. small relative steps) could change magnitudes.
4. **Change-size control is partial.** Direct standardisation over five quantile bins removes most but not
   all of the size difference within bins, and L1 in training-std units is one of several possible size
   measures.
5. **Log-odds circularity** (Section 4.3): the log-odds filter is partly a filter on the explanation.
6. **Tolerance choice.** The log-odds tolerances were chosen from a pilot on test records. Re-checked on
   training records only (90 records, 20,105 label-kept candidates), they admit 70 / 84 / 92 % of
   single-feature and 52 / 64 / 71 % of coupled candidates at t = 0.1 / 0.25 / 0.5: they span the
   distribution of |Δlog-odds| rather than sitting in a saturated tail, so the choice does not depend on
   the test data. (Median |Δlog-odds|: 0.00 single, 0.09 coupled; 90th percentile 0.41 and 1.58.)
7. **Data.** Original CICIDS2017 CSVs with known extraction and labelling issues; class balance altered;
   row order used as a time proxy because the CSVs carry no timestamps; near-duplicate attack flows
   (Section 5).
8. **Replication scale.** The temporal-split (3 seeds) and Wednesday (2 seeds, 50 records per class,
   attack classes capped at 6,000 unique flows) runs are smaller than the main run; they test direction and
   rough size, not precise magnitudes. Detection on the other CICIDS2017 days, and on corrected
   re-extractions of the data (Engelen et al.), is not evaluated.
9. **Seeds are not independent samples.** They share the attack flows; seed agreement shows the result is
   not an artefact of one split, model or record sample, not that it generalises to other networks.
10. **Not an attack.** Candidates are random draws, not optimised against the detector or the
    explanation. The results show how much explanations move under realistic, prediction-preserving
    changes, not the worst case an adversary could achieve. Explanation-directed attacks under the same
    dependency constraints remain open (AL-Essa et al., 2026, future work 1).
11. **Related-work coverage.** AL-Essa et al. (2026) and Tolay (2026) were read in full. The other works
    were checked from abstracts, publisher pages or repository pages (Section 2).

---

## 7. Conclusion

How a local explanation-robustness test is constructed changes its answer. For a tree-based flow detector
on CICIDS2017, requiring perturbed flows to be arithmetically consistent lowers measured SHAP similarity in
every seed and for every metric, and most of that drop is not explained by larger input changes alone.
Confidence filtering on the probability scale does almost nothing for a saturated detector; on the
log-odds scale it raises similarity mainly by discarding data and partly by construction. We recommend that
robustness evaluations for flow-based IDS (i) perturb root quantities and recompute derived features,
(ii) report eligibility denominators and coverage next to every robustness value, (iii) compare conditions
on matched cells and control for input-change size, (iv) report more than one similarity metric, and
(v) state the scale of any confidence tolerance and its relation to SHAP additivity.

---

## Appendix A. Reproduction

```bash
# tests (217 at the time of writing)
python -m pytest -q
# main experiment (Phase 7): 5 seeds, random split
bash experiments/phase7_launch.sh
python -m experiments.summarize_seeds reports/phase7
python -m experiments.make_figures reports/phase7/seed_42 --metric ers      # also: cosine, top5_overlap
# temporal split and second day (Phase 8)
bash experiments/phase8_launch.sh
python -m experiments.summarize_seeds reports/phase8/tuesday
python -m experiments.summarize_seeds reports/phase8/wednesday
# leakage check
python -m experiments.check_leakage --split random
python -m experiments.check_leakage --split temporal --gap 0.05
# log-odds tolerance calibration and circularity check (Phase 9)
python -m experiments.check_margin_tolerances --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --run reports/phase7/seed_42
# headline tables
python -m experiments.build_results_tables \
  --setting "Tuesday, random split=reports/phase7" \
  --setting "Tuesday, temporal split=reports/phase8/tuesday" \
  --setting "Wednesday, temporal split=reports/phase8/wednesday"
```

## References

Bibliographic details were checked against arXiv abstract pages, publisher pages or indexing records on
2026-11-26. Entries marked † could not be checked against the publisher's page.

1. AL-Essa, M., Atoum, M., Imran, M., ALi, W. A., Alassaf, N., & Alsaadi, M. S. (2026). Evaluating the
   robustness of explainable AI methods to adversarial attacks in intrusion and malware detection.
   *Discover Artificial Intelligence*, 6, 1811. doi:10.1007/s44163-026-02587-0.
2. Alvarez-Melis, D., & Jaakkola, T. S. (2018). On the robustness of interpretability methods. *ICML
   Workshop on Human Interpretability in Machine Learning*. arXiv:1806.08049.
3. Bouke, M. A., Sayeed, M. S., Heng, S.-H., Abdullah, A., & Othman, M. (2026). Multi-level distributional
   entropy from flow summary statistics for explainable network intrusion detection. arXiv:2606.29797.
4. Bray, J. R., & Curtis, J. T. (1957). An ordination of the upland forest communities of southern
   Wisconsin. *Ecological Monographs*, 27(4), 325–349.
5. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. 22nd ACM SIGKDD*,
   785–794.
6. Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: The
   CICIDS2017 case study. *IEEE Security and Privacy Workshops (SPW)*, 7–12.
7. Ghorbani, A., Abid, A., & Zou, J. (2019). Interpretation of neural networks is fragile. *Proc. AAAI*,
   33(01), 3681–3688. arXiv:1710.10547.
8. Grini, A., Taheri, O., El Khamlichi, B., & El Fallah-Seghrouchni, A. (2025). Constrained network
   adversarial attacks: Validity, robustness, and transferability. arXiv:2505.01328.
9. Hermosilla, P., Berríos, S., & Allende-Cid, H. (2025). Explainable AI for forensic analysis: A
   comparative study of SHAP and LIME in intrusion detection models. *Applied Sciences*, 15(13), 7329.
   doi:10.3390/app15137329.
10. † Ismail, S. M. M., Ahmed, M. U., & Begum, S. Evaluating explainable hybrid intrusion detection models
   under zero-day conditions. Venue and year to be confirmed (listed as MDPI *AI* 7(9):346 in our search
   notes; the publisher's page could not be reached).
11. Kamath, S., Mittal, S., Deshpande, A., & Balasubramanian, V. N. (2024). Rethinking robustness of model
    attributions. *Proc. AAAI*. arXiv:2312.10534.
12. Lanvin, M., Gimenez, P.-F., Han, Y., Majorczyk, F., Mé, L., & Totel, É. (2023). Errors in the CICIDS2017
    dataset and the significant differences in detection performances it makes. *CRiSIS 2022*, LNCS
    13857, Springer.
13. † Liu, L., Engelen, G., Lynar, T., Essam, D., & Joosen, W. (2022). Error prevalence in NIDS datasets: A
    case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. *IEEE Conference on Communications and Network
    Security (CNS)*.
14. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in
    Neural Information Processing Systems 30*.
15. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding
    with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
16. Munilla, J., & Khammas, R. M. (2026). Evaluation of explainable AI in IoT intrusion detection systems
    under DeepFool adversarial conditions. *Sensors*, 26(10), 2924. doi:10.3390/s26102924.
17. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection
    dataset and intrusion traffic characterization. *Proc. ICISSP*, 108–116.
18. Sheatsley, R., Papernot, N., Weisman, M., Verma, G., & McDaniel, P. (2022). Adversarial examples in
    constrained domains. *Journal of Computer Security* (accepted). arXiv:2011.01183.
19. Tolay, A. (2026). Beyond detection accuracy: Measuring explanation cost, stability, and utility for
    resource-aware IoT intrusion detection. arXiv:2608.10349.
20. Vitorino, J., Oliveira, N., & Praça, I. (2022). Adaptative perturbation patterns: Realistic adversarial
    learning for robust intrusion detection. *Future Internet*, 14(4), 108. doi:10.3390/fi14040108.
