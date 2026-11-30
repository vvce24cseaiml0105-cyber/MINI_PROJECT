"""
Build docs/Gap_Analysis_and_Solutions.docx: the gaps left by Gopa & Shalini (ICADS 2026) and
AL-Essa et al. (Discover AI 2026), and how this project addresses each one.

Result tables are read from reports/gaps/summary (summarize_gaps) and reports/paper_tables, so the
document always matches the experiment outputs.

Usage:
    python -m experiments.make_gap_report
"""

import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches, Cm

ROOT = Path(__file__).resolve().parent.parent
GAPS = ROOT / "reports" / "gaps" / "summary"
OUT = ROOT / "docs" / "Gap_Analysis_and_Solutions.docx"

INK = RGBColor(0x1F, 0x23, 0x28)
MUTED = RGBColor(0x5B, 0x63, 0x6E)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
HEAD_FILL = "DCE6F0"
STATUS_FILL = {"Addressed": "E2F0D9", "New in this work": "E2F0D9", "Partly": "FFF2CC", "Not addressed": "F4CCCC"}


# --------------------------------------------------------------------------- helpers
def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def add_runs(par, text, size=None, color=None):
    """**bold** spans inside text."""
    parts = text.split("**")
    for i, p in enumerate(parts):
        if not p:
            continue
        r = par.add_run(p)
        r.bold = i % 2 == 1
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    return par


def para(doc, text, style=None, size=None, color=None, space_after=6, italic=False):
    p = doc.add_paragraph(style=style)
    add_runs(p, text, size, color)
    if italic:
        for r in p.runs:
            r.italic = True
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(3)
    return p


def table(doc, header, rows, widths, font=8.5, status_col=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        add_runs(c.paragraphs[0], f"**{h}**", font)
        shade(c, HEAD_FILL)
    repeat_header(t.rows[0])
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), font)
            if status_col is not None and i == status_col:
                for k, fill in STATUS_FILL.items():
                    if str(v).startswith(k):
                        shade(cells[i], fill)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def caption(doc, text):
    p = para(doc, text, size=9, color=MUTED, space_after=3)
    p.runs[0].bold = True if p.runs else None
    return p


def figure(doc, path, width_in, text):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width_in))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(doc, text, size=9, color=MUTED)


# --------------------------------------------------------------------------- data
def load_attack():
    g1 = pd.read_csv(GAPS / "G1_attack_levels.csv")
    g2 = pd.read_csv(GAPS / "G2_attack_contrasts.csv")
    return g1, g2


def attack_table_rows(g1):
    rows = []
    order = ["label only", "|dLogOdds| <= 0.5", "|dLogOdds| <= 0.1"]
    lab = {"label only": "Label kept", "|dLogOdds| <= 0.5": "Label + |Δlog-odds| ≤ 0.5",
           "|dLogOdds| <= 0.1": "Label + |Δlog-odds| ≤ 0.1"}
    mlab = {"single": "Unconstrained", "coupled": "Dependency-consistent"}
    for s in dict.fromkeys(g1["Setting"]):
        for c in order:
            for mode in ("single", "coupled"):
                d = g1[(g1.Setting == s) & (g1.Constraint == c) & (g1.Mode == mode)]
                v = {(r.Policy, r.Metric): r["Mean of seeds [min, max]"].split(" [")[0] for _, r in d.iterrows()}
                rows.append([s.split(",")[0], lab[c], mlab[mode],
                             v.get(("random", "ers"), ""), v.get(("guided", "ers"), ""),
                             v.get(("random", "top5_overlap"), ""), v.get(("guided", "top5_overlap"), ""),
                             v.get(("guided", "top1_changed"), "")])
    return rows


def contrast_rows(g2):
    rows = []
    lab = {"label only": "Label kept", "|dLogOdds| <= 0.5": "|Δlog-odds| ≤ 0.5", "|dLogOdds| <= 0.1": "|Δlog-odds| ≤ 0.1"}
    d = g2[(g2.Metric == "ers") & g2.Contrast.str.startswith("optimisation")].copy()
    d["_o"] = d.Constraint.map({k: i for i, k in enumerate(lab)})
    d = d.sort_values(["Setting", "_o"], kind="stable")
    for _, r in d.iterrows():
        rows.append([r.Setting.split(",")[0], lab[r.Constraint],
                     "Unconstrained" if r.Within == "single" else "Dependency-consistent",
                     r["Difference (mean of seeds [min, max])"], r["Seeds with CI excluding 0"]])
    return rows


ALT_LABEL = {
    "shap_ers": "SHAP · ERS", "shap_top5": "SHAP · top-5 overlap", "shap_cosine": "SHAP · cosine",
    "lime_ers": "LIME · ERS (independent seeds)", "lime_top5": "LIME · top-5 (independent seeds)",
    "lime_crn_ers": "LIME · ERS (same seed)", "lime_crn_top5": "LIME · top-5 (same seed)",
    "lime_crn_cosine": "LIME · cosine (same seed)", "lime_cosine": "LIME · cosine (independent seeds)",
    "cf_jaccard": "Counterfactual · feature-set Jaccard", "cf_same_first": "Counterfactual · same first feature",
    "cf_transfer_valid": "Counterfactual · original edit still flips",
}
ALT_ORDER = ["shap_ers", "shap_top5", "lime_crn_ers", "lime_crn_top5", "lime_ers", "lime_top5",
             "cf_jaccard", "cf_same_first", "cf_transfer_valid"]


def alt_rows(g3):
    rows = []
    for s in dict.fromkeys(g3["Setting"]):
        d = g3[g3.Setting == s]
        def val(comp, m):
            r = d[(d.Comparison == comp) & (d.Metric == m)]
            return r["Value (mean of seeds [min, max])"].iloc[0].split(" [")[0] if len(r) else "–"
        def sig(m):
            r = d[(d.Comparison == "coupled - single (matched)") & (d.Metric == m)]
            return r["Seeds with CI excluding 0"].iloc[0] if len(r) else ""
        for m in ALT_ORDER:
            noise = val("noise floor (same input, new seed)", m) if m in ("lime_ers", "lime_top5") else ""
            rows.append([s.split(",")[0], ALT_LABEL[m], noise, val("single", m), val("coupled", m),
                         val("coupled - single (matched)", m), sig(m)])
    return rows


# --------------------------------------------------------------------------- document
def build():
    g1, g2 = load_attack()
    g3 = pd.read_csv(GAPS / "G3_alt_explainers.csv")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.2))
    sec.top_margin = sec.bottom_margin = Cm(2.0)

    st = doc.styles
    st["Normal"].font.name = "Calibri"
    st["Normal"].font.size = Pt(10.5)
    st["Normal"].font.color.rgb = INK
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

    for p_text in (TEXT_TITLE,):
        doc.add_paragraph(p_text, style="Title")
    para(doc, TEXT_SUBTITLE, size=10, color=MUTED, space_after=12)

    # 1 summary
    doc.add_heading("1. Summary", level=1)
    for t in TEXT_SUMMARY:
        para(doc, t)
    for t in TEXT_SUMMARY_BULLETS:
        bullet(doc, t)

    # 2 papers
    doc.add_heading("2. The two papers", level=1)
    table(doc, ["", "Gopa & Shalini (ICADS 2026)", "AL-Essa et al. (Discover AI 2026)", "This project"],
          PAPERS_TABLE, [3.0, 4.6, 4.6, 4.4])

    # 3 inventory
    doc.add_heading("3. Gap inventory", level=1)
    para(doc, TEXT_INVENTORY_INTRO)
    table(doc, ["#", "Gap", "Raised by", "Status", "Where it is handled"], INVENTORY, [0.9, 5.6, 2.6, 2.4, 5.1],
          status_col=3)

    # 4 per gap
    doc.add_heading("4. How each gap was solved", level=1)
    for g in GAP_DETAIL:
        doc.add_heading(g["title"], level=2)
        for label in ("Gap", "Why it matters", "What we did", "Result"):
            if label in g:
                p = doc.add_paragraph()
                add_runs(p, f"**{label}.** ")
                add_runs(p, g[label])
                p.paragraph_format.space_after = Pt(5)
        for b in g.get("bullets", []):
            bullet(doc, b)
        if g.get("table") == "attack":
            caption(doc, "Table 1. Explanation-directed search vs. random walk with the same query budget "
                         "(96 queries per run). Mean over seeds; ERS and top-5 overlap compare the final "
                         "explanation with the original one (1 = unchanged).")
            table(doc, ["Day", "Constraint kept", "Perturbation", "ERS random", "ERS guided",
                        "Top-5 random", "Top-5 guided", "Top-1 changed (guided)"],
                  attack_table_rows(g1), [1.7, 3.4, 2.9, 1.6, 1.6, 1.6, 1.6, 2.0])
            caption(doc, "Table 2. Effect of optimising against the explanation: guided − random, paired "
                         "by record. Mean over seeds [min, max]; last column counts seeds whose 95 % "
                         "record-bootstrap CI excludes 0.")
            table(doc, ["Day", "Constraint", "Perturbation", "ERS guided − random", "Seeds"],
                  contrast_rows(g2), [2.0, 3.0, 3.6, 5.4, 2.6])
            figure(doc, GAPS / "attack_levels.png", 6.3,
                   "Figure 1. Final ERS by constraint, perturbation mode and search policy "
                   "(filled = explanation-directed, open = random walk; bars = range over seeds).")
            for b in g.get("after_table", []):
                bullet(doc, b)
        if g.get("table") == "alt":
            caption(doc, "Table 3. Three explanation paradigms on the same prediction-preserving "
                         "perturbations. Mean over seeds. \"Coupled − single\" uses only slots where both "
                         "perturbations are eligible; last column counts seeds whose 95 % CI excludes 0.")
            table(doc, ["Day", "Explainer · measure", "Noise floor", "Single", "Coupled", "Coupled − single", "Seeds"],
                  alt_rows(g3), [1.7, 5.2, 1.8, 1.6, 1.6, 2.4, 2.3])
            figure(doc, GAPS / "alt_differences.png", 5.8,
                   "Figure 2. Coupled − single on matched slots for each explanation paradigm "
                   "(bars = range over seeds).")
            for b in g.get("after_table", []):
                bullet(doc, b)

    # 5 not addressed
    doc.add_heading("5. Gaps not addressed", level=1)
    para(doc, TEXT_NOT_ADDRESSED_INTRO)
    for b in NOT_ADDRESSED:
        bullet(doc, b)

    # 6 caveats
    doc.add_heading("6. Limits of the new experiments", level=1)
    for b in CAVEATS:
        bullet(doc, b)

    # 7 reproduction
    doc.add_heading("7. Reproduction", level=1)
    para(doc, "All numbers come from files in the repository. Commands (run from the project root):")
    for line in REPRO:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(9)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.5)
    doc.add_paragraph()
    table(doc, ["File", "Contents"], FILES, [7.6, 9.0])

    doc.add_heading("References", level=1)
    for r in REFS:
        p = para(doc, r, size=9.5, space_after=3)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print("written", OUT)


# --------------------------------------------------------------------------- text
TEXT_TITLE = "Open Gaps in Two 2026 XAI-IDS Robustness Papers and How This Project Addresses Them"
TEXT_SUBTITLE = ("XAI-IDS mini-project (CICIDS2017 · XGBoost · TreeSHAP) · gap analysis and new experiments · "
                 "26 November 2026")

TEXT_SUMMARY = [
    "Two 2026 papers study whether intrusion-detection explanations survive adversarial input changes. "
    "Gopa and Shalini (ICADS 2026) train a Random Forest on NSL-KDD, attack it with FGSM and PGD, and claim "
    "that adversarial training restores accuracy while keeping SHAP explanations stable. AL-Essa et al. "
    "(Discover Artificial Intelligence 2026) measure how far SHAP, DALEX and Integrated Gradients move under "
    "FGSM/PGD on CICIDS2017 and CICMalMem22, separating inputs whose prediction is preserved from those "
    "whose prediction flips.",
    "Both papers list open problems. This document collects them (14 in total, Section 3), states which "
    "ones this project solves, and reports two new experiments built for the gaps that were still open: "
    "an explanation-directed attack that keeps the label and the confidence (AL-Essa et al., future work 1), "
    "and an extension from SHAP to a surrogate explainer (LIME) and a counterfactual explainer "
    "(AL-Essa et al., future work 3). Their third future-work item, dependency-consistent perturbations, "
    "was already the core of this project.",
]
TEXT_SUMMARY_BULLETS = []      # filled in by finalise()

PAPERS_TABLE = [
    ["Data", "NSL-KDD (2009), 41 features", "CICIDS2017 (refined), CICMalMem22", "CICIDS2017 Tuesday and Wednesday, original CSVs, de-duplicated"],
    ["Model", "Random Forest (100 trees)", "Dense neural network", "XGBoost"],
    ["Explainer", "SHAP (global mean |SHAP|)", "KernelSHAP, Integrated Gradients, DALEX", "Exact TreeSHAP; plus LIME and counterfactuals (new)"],
    ["Perturbation", "FGSM / PGD, ε = 0.2, no domain constraints", "FGSM / PGD on min–max-scaled features, ℓ∞ only",
     "Observed-value candidates, single-feature vs dependency-consistent (31 rules); explanation-directed search (new)"],
    ["Prediction kept?", "Not separated", "Label-kept vs label-flipped partitions", "Label kept, plus probability and log-odds confidence tolerances"],
    ["Stability metric", "Mean absolute change of global mean |SHAP|", "Top-k overlap, cosine, L1 per sample", "ERS (1 − normalised L1), cosine, top-5 overlap per record"],
    ["Uncertainty", "\"Multiple runs\", no intervals", "Mean ± SD", "Record-level cluster bootstrap CIs; 2–5 full-pipeline seeds per setting"],
]

TEXT_INVENTORY_INTRO = (
    "Gaps marked AL-Essa et al. are the three future-work items and the limitations they state in their "
    "Section 5. Gaps marked Gopa & Shalini are their stated limitations and future work (Section V-D/E), "
    "plus methodological gaps visible in the paper itself. \"New in this work\" means the solution was built "
    "and run for this document; \"Addressed\" means an earlier phase of the project already covered it.")

INVENTORY = [
    ["1", "Explanation-directed attack that preserves label and confidence (worst case, not incidental drift)", "AL-Essa (FW 1)", "New in this work", "src/explanation_attack.py; Section 4.1"],
    ["2", "Perturbations ignore joint feature semantics / dependencies among derived flow statistics", "AL-Essa (FW 2, limitation)", "Addressed", "src/network_constraints.py (31 rules), src/coupled_perturbation.py; Section 4.2"],
    ["3", "Only SHAP / IG / DALEX: extend to surrogate models and counterfactual explanations", "AL-Essa (FW 3)", "New in this work", "src/alt_explainers.py; Section 4.3"],
    ["4", "KernelSHAP sampling noise floor not quantified; part of SHAP drift may be estimator noise", "AL-Essa (limitation)", "Addressed", "src/shap_repeatability.py (TreeSHAP floor = 0); LIME floor measured; Section 4.4"],
    ["5", "One attack family (gradient ℓ∞), one main budget", "AL-Essa (limitation); Gopa (FW 1)", "Addressed", "Black-box search, random candidates, tolerance profile; Sections 4.1, 4.5"],
    ["6", "Confidence preservation not studied; only label kept/flipped", "AL-Essa (FW 1 wording); Gopa", "Addressed", "src/confidence_validator.py; probability and log-odds tolerances; Section 4.5"],
    ["7", "Stability measured on global mean |SHAP|, not per alert; label flips not separated", "Gopa (method)", "Addressed", "src/robustness_metrics.py; label-preserving design; Section 4.6"],
    ["8", "Gradient attacks applied to a tree model that has no input gradient", "Gopa (method)", "Addressed", "Black-box explanation-directed search; Section 4.1"],
    ["9", "Old synthetic dataset (NSL-KDD); validate on CICIDS2017", "Gopa (limitation 1, FW 2)", "Addressed", "Real CICIDS2017 CSVs, two capture days; Section 4.7"],
    ["10", "Generalisation to unseen traffic / attack patterns", "Gopa (limitation 4)", "Partly", "Temporal split, second day, near-duplicate check; Section 4.7"],
    ["11", "No statistical intervals; \"multiple initialisations\" without numbers", "Gopa (method)", "Addressed", "Record bootstrap, per-seed CIs, matched cells; Section 4.8"],
    ["12", "User study with security analysts", "Gopa (limitation 3, FW 3)", "Not addressed", "Section 5"],
    ["13", "Comparison with gradient-based explanations of deep models", "Gopa (FW 4)", "Not addressed", "Section 5"],
    ["14", "Other datasets (UNSW-NB15, CICMalMem22, CICIoT2023), large-scale throughput, continual learning", "Gopa (FW 2, 5, 6); AL-Essa (scope)", "Not addressed", "Section 5"],
]

GAP_DETAIL = []       # filled in by finalise()
NOT_ADDRESSED = []
CAVEATS = []
TEXT_NOT_ADDRESSED_INTRO = ("These gaps need resources outside the project (people, other models, other "
                            "datasets) and are left open. They are listed so they are not claimed by mistake.")

REPRO = [
    "python -m pytest -q",
    "bash experiments/gaps_launch.sh            # 3 Tuesday seeds + 2 Wednesday seeds",
    "python -m experiments.summarize_gaps --setting \"Tuesday, random split=reports/gaps/tuesday\" \\",
    "    --setting \"Wednesday, temporal split=reports/gaps/wednesday\" --out reports/gaps/summary",
    "python -m experiments.make_gap_report",
]
FILES = [
    ["src/explanation_attack.py", "Explanation-directed search (guided) and random-walk baseline; single and coupled modes"],
    ["src/alt_explainers.py", "LIME wrapper and greedy counterfactual explainer"],
    ["src/gap_analysis.py", "Record-level cluster bootstrap and paired contrasts for the new experiments"],
    ["experiments/run_gap_extensions.py", "Runs Part A (attack) and Part B (LIME, counterfactual) for one seed"],
    ["reports/gaps/summary/tables.md", "Seed-level tables G1–G3 used in Tables 1–3"],
    ["reports/paper_tables/tables.md", "Earlier dependency and tolerance results quoted in Sections 4.2 and 4.5"],
    ["tests/test_gap_extensions.py", "Tests: attack keeps label and confidence, coupled flows pass the rules, summaries"],
    ["pages/13_Gap_Extensions.py", "Streamlit page showing the gap-extension results"],
]
REFS = [
    "AL-Essa, M., Atoum, M., Imran, M., ALi, W. A., Alassaf, N., & Alsaadi, M. S. (2026). Evaluating the robustness of "
    "explainable AI methods to adversarial attacks in intrusion and malware detection. Discover Artificial "
    "Intelligence, 6, 1811. https://doi.org/10.1007/s44163-026-02587-0",
    "Gopa, P., & Shalini, T. G. (2026). Adversarial robustness and explainability in intrusion detection systems: "
    "Maintaining XAI integrity under adversarial attacks. 2026 International Conference on Air Defense and Security "
    "(ICADS). https://doi.org/10.1109/ICADS69450.2026.11545463",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.",
    "Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). \"Why should I trust you?\": Explaining the predictions of any "
    "classifier. KDD.",
    "Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset "
    "and intrusion traffic characterization. ICISSP.",
    "Wachter, S., Mittelstadt, B., & Russell, C. (2018). Counterfactual explanations without opening the black box. "
    "Harvard Journal of Law & Technology, 31(2).",
]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from experiments import gap_report_text  # noqa: E402  (narrative, written from the final numbers)
    gap_report_text.finalise(sys.modules[__name__])
    build()
