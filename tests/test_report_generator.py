"""
Unit tests for research report generation in XAI-IDS:
- JSON export serialization
- CSV perturbation export
- ReportLab PDF generation
"""

import pytest
from src.report_generator import export_experiment_json, export_perturbations_csv, generate_pdf_report


def test_export_experiment_json():
    data = {
        "project_title": "XAI-IDS Test",
        "random_seed": 42,
        "evaluation_metrics": {"accuracy": 0.99, "f1_score": 0.98},
    }
    json_str = export_experiment_json(data)
    assert "XAI-IDS Test" in json_str
    assert "0.99" in json_str


def test_export_perturbations_csv():
    records = [
        {"feature_name": "Destination Port", "original_value": 80, "perturbed_value": 8080, "ers": 0.92},
        {"feature_name": "Destination Port", "original_value": 80, "perturbed_value": 21, "ers": 0.45},
    ]
    csv_str = export_perturbations_csv(records)
    assert "Destination Port" in csv_str
    assert "8080" in csv_str
    assert "0.92" in csv_str


def test_generate_pdf_report():
    data = {
        "project_title": "Evaluating Explanation Robustness",
        "dataset_metadata": {"filename": "test.csv"},
        "preprocessing_summary": {"initial_rows": 100, "final_rows": 90, "final_features": 15},
        "evaluation_metrics": {
            "accuracy": 0.965,
            "precision": 0.95,
            "recall": 0.94,
            "f1_score": 0.945,
            "false_positive_rate": 0.02,
            "false_negative_rate": 0.03,
            "confusion_matrix": {"tn": 50, "fp": 1, "fn": 2, "tp": 37},
        },
        "feature_analysis": {
            "feature_summaries": [
                {
                    "feature": "Destination Port",
                    "preserved": 18,
                    "valid": 20,
                    "preservation_rate": 0.90,
                    "mean_ers": 0.884,
                    "median_ers": 0.890,
                    "std_ers": 0.045,
                }
            ]
        },
        "attack_analysis": {
            "attack_summaries": [
                {
                    "attack_category": "FTP-Patator",
                    "evaluated_samples": 5,
                    "preservation_rate": 0.85,
                    "mean_ers": 0.82,
                    "median_ers": 0.84,
                }
            ]
        },
        "statistical_analysis": [
            {
                "test_name": "Mann-Whitney U Test",
                "is_valid": True,
                "interpretation": "Difference between groups is statistically significant.",
            }
        ],
    }

    pdf_bytes = generate_pdf_report(data)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    # PDF magic header
    assert pdf_bytes[:4] == b"%PDF"
