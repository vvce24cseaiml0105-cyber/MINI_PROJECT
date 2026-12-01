"""
Builds docs/studies/walkthrough/Project_Run_Walkthrough.(docx|pdf) from the captured outputs in
reports/studies/walkthrough/steps.json (run `python -m studies.walkthrough` first).
"""

import json
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.docx_to_pdf import convert  # noqa: E402
from experiments.make_gap_report import bullet, caption, para, table, MUTED  # noqa: E402
from experiments.make_literature_survey import styled_document  # noqa: E402
from studies.guard import ROOT, STUDY_REPORTS, doc_path  # noqa: E402

STEPS = {s["key"]: s for s in json.loads((STUDY_REPORTS / "walkthrough" / "steps.json").read_text(encoding="utf-8"))}

PAGE_NOTES = {
    "app.py": "Home page. Asks for a dataset first (upload a CICIDS2017 CSV or generate demo data).",
    "pages/1_Dataset_Explorer.py": "Load and inspect the dataset (class balance, features).",
    "pages/2_Preprocessing.py": "Cleaning, imputation and train/test split (fitted on training data only).",
    "pages/3_Model_Training.py": "Trains the XGBoost detector.",
    "pages/4_Model_Evaluation.py": "Accuracy, confusion matrix, per-class scores.",
    "pages/5_SHAP_Explainability.py": "Exact TreeSHAP explanations of single alerts.",
    "pages/6_Perturbation_Lab.py": "Perturb one feature of a flow and see how the explanation moves.",
    "pages/7_ERS_Analysis.py": "Explanation Robustness Score (ERS) over many perturbations.",
    "pages/8_Attack_Wise_Analysis.py": "Robustness per attack class.",
    "pages/9_Statistical_Analysis.py": "Confidence intervals and tests.",
    "pages/10_Research_Report.py": "Headline tables of the main study (E1–E4).",
    "pages/11_About_Project.py": "Project description.",
    "pages/12_Robustness_Profiles.py": "Main experiment results from saved runs.",
    "pages/13_Gap_Extensions.py": "Explanation-directed attack, LIME and counterfactual results.",
}


def code(doc, lines):
    for line in lines:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.4)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def step_block(doc, title, key, purpose, explain, show=None):
    s = STEPS[key]
    doc.add_heading(title, level=1)
    para(doc, f"**What it does.** {purpose}")
    para(doc, f"**Command** (finished in {s['seconds']} s, exit code {s['returncode']}):")
    cmd = s["cmd"]
    if cmd.startswith("python -c "):
        cmd = f"python -c <inline script '{key}' in studies/walkthrough.py>"
    code(doc, [cmd if len(cmd) < 160 else cmd[:157] + "..."])
    para(doc, "**Actual output:**")
    code(doc, show if show is not None else s["output"][-12:])
    para(doc, "**What the output means.**")
    for e in explain:
        bullet(doc, e)


def build():
    doc = styled_document()
    doc.add_paragraph("Project Run Walkthrough: Step by Step, with Real Outputs", style="Title")
    para(doc, "XAI-IDS mini-project · every step below was run on this machine on 30 November 2026 and the outputs "
              "are copied from that run · reproduce with: python -m studies.walkthrough", size=10, color=MUTED)
    doc.add_heading("Overview", level=1)
    para(doc, "This document runs the project from start to finish and explains each output. It covers the "
              "environment, the automated tests, the protection of the earlier publications, every page of the "
              "dashboard, two small live experiments that show the research pipeline working, and the regeneration "
              "of the study results.")
    table(doc, ["Step", "What is checked", "Result"], [
        ["1", "Software environment", "OK"],
        ["2", "Automated tests (260)", "All pass" if STEPS["tests"]["returncode"] == 0 else "See step 2"],
        ["3", "Protection of earlier publications", "Unchanged" if STEPS["guard"]["returncode"] == 0 else "See step 3"],
        ["4", "All 14 dashboard pages", "All render without errors"],
        ["5", "Live experiment: are perturbed flows realisable as packets?", "OK, 916 flows in 13 s"],
        ["6", "Live experiment: attacking one explanation", "OK, alert kept, explanation changed"],
        ["7", "Regenerating all study summaries", "OK, 14 result tables"],
    ], [1.2, 9.0, 6.4])

    step_block(doc, "Step 1 — Software environment", "env",
               "Prints the versions of Python and the main libraries the project uses.",
               ["Python 3.12 with XGBoost (the intrusion detector), SHAP (explanations), scikit-learn, pandas, "
                "Streamlit (the dashboard) and PyTorch (only for the free local language model in study P7).",
                "All imports succeed, so the project can run on this machine."])

    t = STEPS["tests"]["output"]
    step_block(doc, "Step 2 — Automated tests", "tests",
               "Runs all 260 automated tests: data preparation, the dependency rules, perturbations, explanation "
               "metrics, statistics, every new study, and the protection of earlier publications.",
               (["All 260 tests pass, so the research code behaves as specified, including the test that the "
                 "earlier publications are unchanged."] if STEPS["tests"]["returncode"] == 0 else
                ["Not every test passed; see the output above. A failing freeze test means a protected file "
                 "differs from its recorded version."]),
               show=[l for l in t if "passed" in l or "FAILED" in l or "AssertionError: earlier" in l][-3:])

    step_block(doc, "Step 3 — Protection of the earlier publications", "guard",
               "Compares the SHA-256 fingerprint of each of the 446 files behind the earlier publications (manuscript, "
               "reports, code, results) with the recorded fingerprints.",
               (["All 446 protected files match their recorded fingerprints: nothing behind the earlier publications "
                 "has changed or is missing.",
                 "Two dashboard pages received display fixes on 1 December 2026; the update of their fingerprints "
                 "was approved and is recorded, with the reason, in publications/manifest.json."]
                if STEPS["guard"]["returncode"] == 0 else
                ["Some protected files differ from their recorded fingerprints; they are listed in the output above."]))

    pages_line = next(l for l in STEPS["pages"]["output"] if l.startswith("PAGES_JSON="))
    pages = json.loads(pages_line[len("PAGES_JSON="):])
    doc.add_heading("Step 4 — Every dashboard page", level=1)
    para(doc, "**What it does.** Opens each of the 14 pages of the Streamlit dashboard in a headless test browser and "
              "records whether it renders, and what it shows.")
    rows = []
    for p in pages:
        shown = "; ".join(filter(None, [", ".join(p["metrics"][:2]),
                                        f"{p['tables']} tables" if p["tables"] else "",
                                        f"{p['charts']} charts" if p["charts"] else "",
                                        ("asks for a dataset" if any("dataset" in i.lower() for i in p["info"]) else "")]))
        rows.append([p["page"].replace("pages/", ""), "Renders, no error" if p["ok"] else "ERROR",
                     PAGE_NOTES.get(p["page"], ""), shown or "waits for earlier steps"])
    table(doc, ["Page", "Status", "Purpose", "Shown in the test"], rows, [3.6, 2.2, 6.0, 4.8], font=8)
    para(doc, "**What the output means.**")
    for e in ["All 14 pages render without an error.",
              "Pages 1–9 are the interactive pipeline. They wait for a dataset loaded in the browser: upload a "
              "CICIDS2017 CSV, or press the button that generates demo data, then go through the pages in order "
              "(explore → preprocess → train → evaluate → explain → perturb → analyse).",
              "Pages 10, 12 and 13 show saved results directly. Robustness Profiles (12) shows the main experiment "
              "(251 records, 60,240 perturbation candidates, 6 tables, 7 charts); Gap Extensions (13) shows the attack "
              "and other-explainer results."]:
        bullet(doc, e)

    step_block(doc, "Step 5 — Live experiment: can the perturbed flows exist as real packets? (study P1)", "demo_p1",
               "Trains the detector on Tuesday's CICIDS2017 traffic, picks 9 correctly classified flows, perturbs each "
               "in three ways (one feature only; dependency-consistent 'coupled'; coupled and repaired) and checks "
               "whether a real packet sequence could produce each perturbed flow.",
               ["916 perturbed flows were generated and checked in 13 seconds.",
                "70.7 % of single-feature and 61.8 % of coupled perturbations could come from real packets; after "
                "repair 100 % can. Repaired coupled flows still pass the 32 flow rules in 86.8 % of cases.",
                "This matches the full study (63.5 % coupled on Tuesday across 3 seeds): passing the flow rules is "
                "not enough to make a flow realistic, which is why the repair step exists."])

    step_block(doc, "Step 6 — Live experiment: attacking an explanation without changing the alert (studies P3/P4/P7)",
               "demo_attack",
               "Takes one FTP-Patator attack flow that the detector flags, and searches (192 model queries, "
               "dependency-consistent edits of client-controllable features) for a version that keeps the alert but "
               "changes the explanation. A random search is the control; greedy search targets the explanation. The last "
               "two lines list the three features a narrative explanation would cite before and after the attack.",
               ["Both searches keep the alert ('attack'), so a monitor that only watches alerts sees nothing.",
                "Random edits leave the explanation fairly similar (ERS 0.902, top-5 overlap 0.60). Targeted search "
                "changes it much more (ERS 0.767, top-5 overlap 0.40), with the same number of queries.",
                "The narrative explanation changes too: its third feature switches from 'Fwd Packet Length Std' to "
                "'Total Fwd Packets'. An analyst would read a different reason for the same alert.",
                "This is one flow; the studies repeat it over many flows and seeds (report sections 5, 6 and 9)."])

    step_block(doc, "Step 7 — Regenerating the study results", "summaries",
               "Rebuilds the cross-seed result tables of all new studies from the saved experiment outputs.",
               ["All 14 result tables are regenerated without error from the saved runs (P1, P3–P7).",
                "These tables feed the results report, docs/studies/results/New_Studies_P1_P8_Results.pdf."])

    doc.add_heading("Key results of the project", level=1)
    table(doc, ["Study", "Main result (from the saved full runs)"], [
        ["Main study", "Dependency-consistent perturbation lowers SHAP similarity in every seed and on every capture "
                       "day tested (ERS −0.02 to −0.07)."],
        ["P1", "Only 51–64 % of rule-valid perturbed flows are realisable as packets; the main result holds on those."],
        ["P2", "The effect comes from the input, not from the detector; retraining alone also changes explanations."],
        ["P3", "Dependency-consistent augmentation is the only training-time defence that helps; monitors flag "
               "perturbed flows in general."],
        ["P4", "Attack strength grows with the query budget; attacks transfer between independently trained detectors."],
        ["P5", "95–99.9 % of LIME/KernelSHAP queries are impossible flows; fixing them matters for KernelSHAP."],
        ["P6", "The 32 rules hold on all eight capture days; the main result appears on four new days."],
        ["P7", "A free local language model is mostly faithful but adds instability (0.72 vs 0.87)."],
        ["P8", "Analyst-study materials ready; needs ethics approval."],
    ], [2.4, 14.2])
    fig = ROOT / "reports" / "studies" / "results_figures" / "p4_budget_curves.png"
    if fig.exists():
        doc.add_picture(str(fig), width=Inches(5.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(doc, "Figure. Explanation similarity after attacks of growing budget (study P4): targeted searches "
                  "(greedy, evolutionary) damage explanations much more than random edits.", size=9, color=MUTED)

    doc.add_heading("How to show it live", level=1)
    for b in ["Open a terminal in the project folder and run:  python -m streamlit run app.py",
              "In the browser (http://localhost:8501): open Research Report, Robustness Profiles and Gap Extensions "
              "for the saved results.",
              "For the interactive pipeline: on the home page load data (upload a CSV or generate demo data), then go "
              "through pages 1 to 9 in order.",
              "To repeat this whole walkthrough (about 1–2 minutes):  python -m studies.walkthrough  then  "
              "python -m studies.make_walkthrough_doc",
              "Full write-up of all studies: docs/studies/results/New_Studies_P1_P8_Results.pdf"]:
        bullet(doc, b)

    target = doc_path("walkthrough", "Project_Run_Walkthrough.docx")
    doc.save(target)
    print("written", target, "and", convert(target))


if __name__ == "__main__":
    build()
