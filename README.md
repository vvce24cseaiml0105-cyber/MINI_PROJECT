# XAI-IDS: Evaluating Explanation Robustness of XGBoost-Based Network Intrusion Detection Under Prediction-Preserving Feature Perturbations

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-TreeExplainer-brightgreen.svg)](https://shap.readthedocs.io/)
[![Tests](https://img.shields.io/badge/pytest-30%20passed-success.svg)](https://docs.pytest.org/)
[![SDG Alignment](https://img.shields.io/badge/SDG-9%20%7C%2016-008080.svg)](https://sdgs.un.org/)

---

## 🔬 1. Project Overview & Research Problem

Network Intrusion Detection Systems (NIDS) employ machine learning ensembles to distinguish benign network flows from malicious cyber-attacks. While supervised models frequently achieve high empirical classification metrics (Accuracy > 95%), **classification accuracy alone does not establish whether the model's explanations are stable or trustworthy**.

Under subtle network flow variations (e.g. shifts in port numbers or TCP flag counts), an intrusion detection model may continue to predict the exact same classification decision, while its internal feature attributions (**SHAP values**) fluctuate dramatically. This explanation volatility undermines trust in automated Security Operations Centres (SOCs), where human analysts rely on explanations for triage and threat verification.

### Core Research Focus
The **XAI-IDS** framework systematically investigates explanation stability under **constrained, prediction-preserving feature perturbations**:
1. Preprocesses network flow data from the Canadian Institute for Cybersecurity **CICIDS2017** dataset.
2. Trains a fixed supervised **XGBoost** binary classifier (`0 = Benign`, `1 = Attack`).
3. Computes local feature attribution vectors using **SHAP TreeExplainer**.
4. Applies constrained, observed-domain mutations to key features (e.g., `Destination Port`, `Fwd PSH Flags`, `URG Flag Count`, `PSH Flag Count`, `ACK Flag Count`).
5. Filters candidates to those that **preserve the original predicted class** ($\hat{y}_{\text{pert}} = \hat{y}_{\text{orig}}$).
6. Computes the **Explanation Robustness Score (ERS)** to quantify explanation similarity.
7. Conducts feature-wise, attack-wise (e.g. `FTP-Patator` vs `SSH-Patator`), and non-parametric statistical evaluations (Mann-Whitney U, Wilcoxon, Cliff's delta).
8. Exports formal academic research reports (PDF, JSON, CSV).

---

## 📐 2. Operational Explanation Robustness Score (ERS)

The synopsis identifies a normalized, symmetric score where higher values reflect greater explanation stability. The prototype implements and labels this candidate formulation as:

> **Operational ERS Definition — Normalised SHAP Explanation Similarity**

Let $\phi$ be the baseline SHAP explanation vector for the Attack class.  
Let $\phi'$ be the perturbed SHAP explanation vector under a prediction-preserving candidate.

1. **L1 Explanation Distance ($\delta$):**
   $$\delta = \sum_{i=1}^{D} |\phi_i - \phi'_i|$$

2. **Mean Explanation Mass ($\text{magnitude}$):**
   $$\text{magnitude} = \frac{\sum_{i=1}^{D} |\phi_i| + \sum_{i=1}^{D} |\phi'_i|}{2}$$

3. **Normalized Operational ERS:**
   $$\text{ERS} = 1 - \frac{\delta}{2 \times \text{magnitude}} \quad \text{when } \text{magnitude} > 0$$
   $$\text{ERS} = 1.0 \quad \text{when } \text{magnitude} = 0 \text{ (zero-attribution edge case)}$$

### Mathematical Properties:
- **Bounded:** $\text{ERS} \in [0.0, 1.0]$.
- **Symmetric:** $\text{ERS}(\phi, \phi') = \text{ERS}(\phi', \phi)$.
- **Identity:** $\text{ERS}(\phi, \phi) = 1.0$.
- **Orthogonal / Disjoint Support:** $\text{ERS} = 0.0$.

*Disclaimer: ERS measures local explanation similarity; it does not claim to verify ground-truth causal correctness.*

---

## 🗂️ 3. Architecture & Directory Structure

```text
MINI_PROJECT/
├── app.py                      # Executive Overview & Live Research Dashboard
├── requirements.txt            # Pinned project dependencies
├── README.md                   # Comprehensive academic guide & manual
├── .gitignore                  # Git ignore rules for data, models, environments
│
├── pages/                      # Multi-Page Streamlit Dashboard
│   ├── 1_Dataset_Explorer.py   # Ingestion, preview, schema diagnostics, sampling
│   ├── 2_Preprocessing.py      # Cleaning, duplicate removal, leakage protection, train/test split
│   ├── 3_Model_Training.py     # XGBoost binary classification & safe JSON artifact export
│   ├── 4_Model_Evaluation.py   # Test metrics, confusion matrix, FPR/FNR, ROC/PR curves
│   ├── 5_SHAP_Explainability.py# TreeExplainer, local waterfall bars, global importance
│   ├── 6_Perturbation_Lab.py   # Interactive perturbation testing & prediction-preservation check
│   ├── 7_ERS_Analysis.py       # Feature-wise ERS box plots & distribution metrics
│   ├── 8_Attack_Wise_Analysis.py# FTP-Patator vs SSH-Patator comparative evaluation
│   ├── 9_Statistical_Analysis.py# Mann-Whitney U, Wilcoxon, Cliff's delta, Holm correction
│   ├── 10_Research_Report.py   # Academic PDF, JSON archive, and CSV log exports
│   └── 11_About_Project.py     # Methodology, limitations, workflow diagram, SDG alignment
│
├── src/                        # Core Scientific Backend Modules
│   ├── __init__.py
│   ├── config.py               # Hyperparameters, palette, feature rules, paths
│   ├── data_loader.py          # CSV loader, chunking, diagnostics, synthetic demo-data generator
│   ├── preprocessing.py        # Leakage-free preprocessing pipeline & stratified splitting
│   ├── model_training.py       # XGBClassifier manager & native JSON persistence
│   ├── evaluation.py           # Empirical evaluation metrics & error analysis
│   ├── explainability.py       # SHAP TreeExplainer manager & multi-dimensional array extraction
│   ├── perturbation.py         # Constrained perturbation engine & preservation logic
│   ├── ers.py                  # Operational ERS formulation & interpretations
│   ├── attack_analysis.py      # Feature-wise and attack-wise batch evaluation suites
│   ├── statistics_analysis.py  # Non-parametric tests, Cliff's delta & record aggregation
│   ├── report_generator.py     # PDF generation (ReportLab), JSON archive & CSV exports
│   ├── ui_helpers.py           # Dark cybersecurity styling, Plotly templates, badges
│   └── validation.py           # Domain constraint validators & custom exceptions
│
├── tests/                      # Automated Verification Test Suite (30 Tests)
│   ├── __init__.py
│   ├── test_preprocessing.py   # Normalization, binary conversion, missing/inf handling
│   ├── test_ers.py             # ERS identity, bounds, symmetry, zero-vectors
│   ├── test_perturbation.py    # Port bounds, binary flag constraints, NaN rejection
│   ├── test_prediction_preservation.py # Fixed-model preservation logic checks
│   ├── test_statistics.py      # Cliff's delta, Mann-Whitney U, Wilcoxon, Holm correction
│   ├── test_attack_analysis.py # Missing category reporting & metrics summaries
│   └── test_report_generator.py# ReportLab PDF compilation, JSON/CSV exports
│
├── data/                       # Dataset directory (raw CICIDS2017 CSVs)
│   └── README.md
├── artifacts/                  # Stores trained model JSON and training metadata
│   └── README.md
└── reports/                    # Stores exported experiment PDFs, JSONs, and CSVs
    └── README.md
```

---

## ⚙️ 4. Installation & Environment Setup

### Prerequisites
- Python 3.11 or 3.12 installed on your system.
- Windows PowerShell, Command Prompt, or Linux/macOS terminal.

### Step 1: Clone or Navigate to the Project Root
```powershell
cd d:\MINI_PROJECT
```

### Step 2: Create a Virtual Environment
```powershell
python -m venv venv
```

### Step 3: Activate the Virtual Environment
**On Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```
*(If PowerShell restricts script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` first).*

**On Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 4: Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 🚀 5. Running the Application & First Experiment

### Launch the Streamlit Research Interface
```powershell
streamlit run app.py
```
The application will launch in your browser at `http://localhost:8501`.

### Step-by-Step Workflow Guide:

1. **Dataset Explorer (`pages/1_Dataset_Explorer.py`):**
   - Upload a raw CICIDS2017 CSV file (e.g. `Tuesday-WorkingHours.pcap_ISCX.csv`). For interface testing only, **"Generate Synthetic Demo Data"** creates randomly generated flows with CICIDS2017 column names; these are not real traffic and must not be used for reported results.
   - Review duplicate rows, duplicate columns, infinite values, and class balance.

2. **Data Preprocessing (`pages/2_Preprocessing.py`):**
   - Select duplicate row policy (e.g. `Drop Duplicate Rows`).
   - Ensure `Remove Duplicate Feature Columns` and `Remove Potential Leakage Identifiers` are checked.
   - Click **"Execute Preprocessing & Partitioning Pipeline"**.

3. **Model Training (`pages/3_Model_Training.py`):**
   - Configure tree depth (`max_depth = 6`), estimators (`n_estimators = 100`), and learning rate.
   - Click **"Train XGBoost Classifier"**. The model artifact is safely saved in native JSON format.

4. **Model Evaluation (`pages/4_Model_Evaluation.py`):**
   - Inspect Test Accuracy, Detection Rate (Recall), Precision, F1-Score, False Positive Rate (FPR), False Negative Rate (FNR), and the Confusion Matrix heatmap.

5. **SHAP Explainability (`pages/5_SHAP_Explainability.py`):**
   - Select any test flow instance to view its local SHAP waterfall / horizontal contribution chart.
   - Inspect global feature importance across test flows.

6. **Perturbation Lab (`pages/6_Perturbation_Lab.py`):**
   - Choose a target feature (e.g., `Destination Port`, `Fwd PSH Flags`, or `URG Flag Count`).
   - Select `Observed Domain Values (Training Distribution)` strategy and set candidate count.
   - Click **"Execute Controlled Perturbations"**.
   - Inspect the prediction preservation check and the resulting ERS scatter plot.

7. **ERS Analysis (`pages/7_ERS_Analysis.py`):**
   - Run the multi-feature robustness suite across `Destination Port`, `Fwd PSH Flags`, `URG Flag Count`, etc.
   - Inspect ERS distribution box plots and preservation rate bars.

8. **Attack-Wise Analysis (`pages/8_Attack_Wise_Analysis.py`):**
   - Select `FTP-Patator` vs `SSH-Patator` vs `BENIGN`.
   - Run comparative perturbation analysis to detect attack-specific explanation fragility.

9. **Statistical Analysis (`pages/9_Statistical_Analysis.py`):**
   - Select groups to compare and run the **Mann-Whitney U test** or **Wilcoxon test**.
   - Review **Cliff's delta** effect size magnitude and **Holm-Bonferroni** adjusted p-values.

10. **Research Report (`pages/10_Research_Report.py`):**
    - Click **"Download PDF Research Report"** to export an academic report with formal tables, methodology, and ERS equations.
    - Export raw perturbations as CSV or the complete run state as JSON.

---

## 🧪 6. Automated Testing

The project includes an automated test suite covering all 14 mandatory areas:
```powershell
pytest tests/ -v
```

The suite has grown with the research extension (dependency rules, coupled perturbation, confidence
tolerances, robustness profiles, temporal split); run `python -m pytest -q` for the current count.

### Research extension: dependency-aware, confidence-conditioned robustness study

Command-line experiments live in `experiments/`; results go to `reports/` (git-ignored) and can be browsed
on the **Robustness Profiles** dashboard page. The draft paper with all results is
[docs/manuscript.md](docs/manuscript.md).

| Step | Command |
|---|---|
| Main run, 5 seeds, random split | `bash experiments/phase7_launch.sh` |
| Temporal split + Wednesday replication | `bash experiments/phase8_launch.sh` |
| Seed summary and forest plot | `python -m experiments.summarize_seeds reports/phase7` |
| Figures for one run | `python -m experiments.make_figures reports/phase7/seed_42 --metric ers` |
| Near-duplicate leakage check | `python -m experiments.check_leakage --split temporal` |
| Log-odds tolerance checks | `python -m experiments.check_margin_tolerances --csv <Tuesday CSV> --run reports/phase7/seed_42` |
| Headline tables | `python -m experiments.build_results_tables --setting "Name=reports/phase7" ...` |
| Gap extensions: explanation-directed search, LIME, counterfactuals | `bash experiments/gaps_launch.sh` |
| Gap-extension seed summary, tables and figures | `python -m experiments.summarize_gaps --setting "Name=reports/gaps/tuesday" ...` |

The gap extensions cover future-work items 1 and 3 of AL-Essa et al. (2026, *Discover AI* 6:1811):
an attack that targets the explanation while keeping the label and confidence, and robustness of other
explanation types. Results are on the **Gap Extensions** dashboard page.

The real CICIDS2017 CSVs are expected at `D:/` (see the launch scripts); the in-app "benchmark dataset" is
synthetic and is not CICIDS2017.

### Original Test Areas (first release):
- `test_preprocessing.py`: Normalization, duplicate column removal, missing/inf value imputation, binary target encoding, feature order preservation.
- `test_ers.py`: Mathematical identity ($\text{ERS}=1.0$), different vectors, zero-vectors edge case, symmetry, bounded $[0.0, 1.0]$, NaN/inf rejection.
- `test_perturbation.py`: Port range enforcement ($0-65535$), binary TCP flags $\{0, 1\}$, count sanity checks.
- `test_prediction_preservation.py`: Model invariant prediction preservation logic on fixed models.
- `test_statistics.py`: Cliff's delta exact formula, dominance bounds, Mann-Whitney U, Wilcoxon, Holm-Bonferroni correction, record aggregation.
- `test_attack_analysis.py`: Explicit reporting of missing attack categories without silent substitutions.
- `test_report_generator.py`: Native ReportLab PDF compilation, JSON archive serialization, CSV export.

---

## 🌐 7. How to Obtain Official CICIDS2017 Dataset Files

To test on full multi-gigabyte PCAP captures from the Canadian Institute for Cybersecurity:
1. Visit the official UNB repository:  
   [Canadian Institute for Cybersecurity (CIC) IDS 2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html)
2. Recommended CSV files:
   - `Tuesday-WorkingHours.pcap_ISCX.csv` (contains **FTP-Patator** and **SSH-Patator** brute-force attacks).
   - `Wednesday-workingHours.pcap_ISCX.csv` (contains DoS GoldenEye, DoS Slowloris, Heartbleed).
   - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` (contains PortScan).
3. Place files in `data/` or upload via the web interface.

---

## ⚠️ 8. Academic Limitations & Ethics

1. **Non-Causal Explanation Nature:** SHAP TreeExplainer attributions reflect mathematical credit assignment inside the XGBoost tree ensemble; they do not establish physical causal laws of computer networking.
2. **Feature Manifold Limitations:** While individual feature values respect observed empirical domains, perturbed combinations of features may deviate from joint packet manifolds.
3. **Fixed Classifier Evaluation:** The model is evaluated in a static, pre-trained state. It is never retrained during perturbation testing.

---

## 🌍 9. UN Sustainable Development Goals (SDG) Alignment

- **SDG 9: Industry, Innovation and Infrastructure (Target 9.1 & 9.5)**  
  Strengthens resilient digital cyber-infrastructure by ensuring that autonomous machine learning systems deployed in network security are auditable, stable, and systematically verified against explanation fragility.
- **SDG 16: Peace, Justice and Strong Institutions (Target 16.6)**  
  Fosters institutional transparency and accountability by preventing black-box opacity in automated threat identification.

---

## 📄 License
Academic Research Prototype — Developed for Educational, Academic Evaluation, and Scientific Research Purposes.
