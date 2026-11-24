"""
Report generation engine for XAI-IDS:
- Machine-readable JSON experiment archive
- Tabular CSV perturbation result export
- Academic-quality PDF research report (via ReportLab)
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import io
import pandas as pd
import numpy as np

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

from src.config import ERS_FORMULA_VERSION, ERS_DEFINITION_TITLE, REPORTS_DIR
from src.validation import format_rate


def export_experiment_json(experiment_data: Dict[str, Any]) -> str:
    """Serializes experiment state into a formatted JSON string."""
    def default_serializer(obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, Path):
            return str(obj)
        return str(obj)

    return json.dumps(experiment_data, indent=2, default=default_serializer)


def export_perturbations_csv(perturbation_records: List[Dict[str, Any]]) -> str:
    """Converts perturbation records list to CSV text."""
    if not perturbation_records:
        return "No perturbation records available.\n"
    
    # Exclude raw arrays for clean tabular export
    clean_records = []
    for r in perturbation_records:
        cr = {k: v for k, v in r.items() if k not in ("perturbed_shap_vec", "original_shap_vector")}
        clean_records.append(cr)
        
    df = pd.DataFrame(clean_records)
    return df.to_csv(index=False)


def generate_pdf_report(
    experiment_data: Dict[str, Any],
    output_filename: str = "XAI_IDS_Research_Report.pdf"
) -> bytes:
    """
    Builds a professional, academic PDF research report summarizing
    the experimental evaluation of explanation robustness under prediction-preserving perturbations.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#0284C7"),
    )
    heading2_style = ParagraphStyle(
        "DocH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )
    code_style = ParagraphStyle(
        "DocCode",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F1F5F9"),
    )
    alert_style = ParagraphStyle(
        "DocAlert",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#92400E"),
    )

    elements = []

    # Title & Metadata
    elements.append(Paragraph("XAI-IDS: Academic Research Experiment Report", title_style))
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(
        "Evaluating Explanation Robustness of XGBoost-Based Network Intrusion Detection "
        "Under Prediction-Preserving Feature Perturbations", subtitle_style
    ))
    elements.append(Spacer(1, 8))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=10))

    # 1. Executive Summary & Problem
    elements.append(Paragraph("1. Research Problem & Objective", heading2_style))
    elements.append(Paragraph(
        "Network intrusion detection systems rely on supervised tree ensembles to separate benign traffic from malicious flows. "
        "However, classification accuracy does not establish explanation stability. A model may assign identical predictions "
        "to an original network flow and a perturbed variant, while local SHAP attributions shift substantially. "
        "This project systematically evaluates explanation robustness under constrained, observed-domain perturbations.",
        body_style
    ))
    elements.append(Spacer(1, 8))

    # 2. Experimental Configuration Table
    elements.append(Paragraph("2. Experimental Configuration & Dataset", heading2_style))
    ds_meta = experiment_data.get("dataset_metadata", {})
    prep_meta = experiment_data.get("preprocessing_summary", {})
    model_meta = experiment_data.get("model_metadata", {})

    cfg_data = [
        ["Parameter", "Configuration Value"],
        ["Dataset File", str(ds_meta.get("filename", "Unknown"))],
        ["Data Source", "SYNTHETIC demo data (NOT CICIDS2017)" if ds_meta.get("is_synthetic") else "Uploaded CSV (as provided)"],
        ["Total Rows Loaded", str(prep_meta.get("initial_rows", "N/A"))],
        ["Final Cleaned Rows", str(prep_meta.get("final_rows", "N/A"))],
        ["Active Features", str(prep_meta.get("final_features", "N/A"))],
        ["Train / Test Ratio", "80% Train / 20% Held-Out Test (Stratified)"],
        ["Random Seed", str(experiment_data.get("random_seed", 42))],
        ["ERS Formula Version", str(experiment_data.get("ers_formula_version", ERS_FORMULA_VERSION))],
        ["XGBoost Depth / Trees", f"{model_meta.get('hyperparameters', {}).get('max_depth', 6)} / {model_meta.get('hyperparameters', {}).get('n_estimators', 100)}"],
    ]

    t_cfg = Table(cfg_data, colWidths=[200, 320])
    t_cfg.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    elements.append(t_cfg)
    elements.append(Spacer(1, 10))

    # 3. Model Evaluation Table
    elements.append(Paragraph("3. Classification Performance (Held-Out Test Data)", heading2_style))
    eval_meta = experiment_data.get("evaluation_metrics", {})
    if eval_meta:
        cm = eval_meta.get("confusion_matrix", {})
        eval_data = [
            ["Metric", "Value", "Metric", "Value"],
            ["Accuracy", f"{eval_meta.get('accuracy', 0):.4f}", "Recall (Detection Rate)", f"{eval_meta.get('recall', 0):.4f}"],
            ["Precision (Attack)", f"{eval_meta.get('precision', 0):.4f}", "F1-Score", f"{eval_meta.get('f1_score', 0):.4f}"],
            ["False Positive Rate (FPR)", f"{eval_meta.get('false_positive_rate', 0):.4f}", "False Negative Rate (FNR)", f"{eval_meta.get('false_negative_rate', 0):.4f}"],
            ["True Negatives (TN)", str(cm.get("tn", "N/A")), "True Positives (TP)", str(cm.get("tp", "N/A"))],
            ["False Positives (FP)", str(cm.get("fp", "N/A")), "False Negatives (FN)", str(cm.get("fn", "N/A"))],
        ]
        t_eval = Table(eval_data, colWidths=[130, 130, 130, 130])
        t_eval.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8.5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        elements.append(t_eval)
    else:
        elements.append(Paragraph("Model evaluation metrics not yet computed.", alert_style))
    elements.append(Spacer(1, 10))

    # 4. Mathematical ERS Definition
    elements.append(Paragraph("4. Explanation Robustness Score (ERS) Operational Definition", heading2_style))
    elements.append(Paragraph(
        "Candidate Normalised SHAP Explanation Similarity:<br/>"
        "&nbsp;&nbsp;&bull; delta = &sum; |&phi;<sub>i</sub> - &phi;'<sub>i</sub>| (L1 explanation distance)<br/>"
        "&nbsp;&nbsp;&bull; magnitude = (&sum; |&phi;<sub>i</sub>| + &sum; |&phi;'<sub>i</sub>|) / 2 (Mean explanation mass)<br/>"
        "&nbsp;&nbsp;&bull; ERS = 1 - (delta / (2 &times; magnitude)) when magnitude &gt; 0, and 1.0 when magnitude == 0.<br/>"
        "Bounded in [0.0, 1.0] and symmetric. Higher scores indicate greater explanation stability.",
        code_style
    ))
    elements.append(Spacer(1, 10))

    # 5. Feature-Wise Robustness Results
    elements.append(Paragraph("5. Feature-Wise Robustness Evaluation", heading2_style))
    feat_res = experiment_data.get("feature_analysis", {}).get("feature_summaries", [])
    if feat_res:
        f_table_data = [["Feature", "Preserved / Valid", "Preserv. Rate", "Mean ERS", "Median ERS", "Std ERS"]]
        for f in feat_res:
            f_table_data.append([
                str(f.get("feature", "")),
                f"{f.get('preserved', 0)} / {f.get('valid', 0)}",
                format_rate(f.get('preservation_rate'), 2),
                f"{f.get('mean_ers', 0):.4f}" if f.get('mean_ers') is not None else "N/A",
                f"{f.get('median_ers', 0):.4f}" if f.get('median_ers') is not None else "N/A",
                f"{f.get('std_ers', 0):.4f}" if f.get('std_ers') is not None else "N/A",
            ])
        t_f = Table(f_table_data, colWidths=[140, 95, 75, 70, 70, 70])
        t_f.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        elements.append(t_f)
    else:
        elements.append(Paragraph("Feature-wise perturbation suite has not yet been executed.", alert_style))
    elements.append(Spacer(1, 10))

    # 6. Attack-Wise Robustness Results
    elements.append(Paragraph("6. Attack-Wise Robustness Evaluation", heading2_style))
    atk_res = experiment_data.get("attack_analysis", {}).get("attack_summaries", [])
    if atk_res:
        a_table_data = [["Attack Class", "Evaluated Samples", "Preserv. Rate", "Mean ERS", "Median ERS"]]
        for a in atk_res:
            a_table_data.append([
                str(a.get("attack_category", "")),
                str(a.get("evaluated_samples", 0)),
                format_rate(a.get('preservation_rate'), 2),
                f"{a.get('mean_ers', 0):.4f}" if a.get('mean_ers') is not None else "N/A",
                f"{a.get('median_ers', 0):.4f}" if a.get('median_ers') is not None else "N/A",
            ])
        t_a = Table(a_table_data, colWidths=[160, 100, 100, 80, 80])
        t_a.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        elements.append(t_a)
    else:
        elements.append(Paragraph("Attack-wise evaluation has not yet been executed.", alert_style))
    elements.append(Spacer(1, 10))

    # 7. Statistical Tests & Effect Sizes
    elements.append(Paragraph("7. Non-Parametric Statistical Comparisons", heading2_style))
    stat_res = experiment_data.get("statistical_analysis", [])
    if stat_res:
        for s in stat_res:
            if s.get("is_valid", False):
                elements.append(Paragraph(f"&bull; <b>{s.get('test_name')}:</b> {s.get('interpretation')}", body_style))
                elements.append(Spacer(1, 3))
    else:
        elements.append(Paragraph("Statistical comparison tests not recorded.", alert_style))
    elements.append(Spacer(1, 10))

    # 8. Limitations & Sustainability Alignment
    elements.append(Paragraph("8. Research Limitations & SDG Alignment", heading2_style))
    elements.append(Paragraph(
        "<b>Academic Disclaimers:</b><br/>"
        "1. ERS is an operational similarity metric; it does not establish causal security guarantees or ground-truth feature relevance.<br/>"
        "2. Observed-domain perturbations sample individual realistic values, but feature correlations across the full flow vector may still yield out-of-distribution traffic patterns.<br/>"
        "3. High classification accuracy on benchmark splits does not prevent explanation fragility.<br/>"
        "<b>Sustainable Development Goals Alignment:</b><br/>"
        "&bull; <b>SDG 9 (Industry, Innovation & Infrastructure):</b> Strengthens resilient cyber-infrastructure through trustworthy, auditable machine learning systems.<br/>"
        "&bull; <b>SDG 16 (Peace, Justice & Strong Institutions):</b> Promotes transparency and verifiable accountability in autonomous security decision frameworks.",
        body_style
    ))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
