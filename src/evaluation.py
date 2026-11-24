"""
Model evaluation metrics, confusion matrix, ROC/PR curves for XAI-IDS.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)


def evaluate_model_performance(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes rigorous evaluation metrics from test data.
    Safely handles zero-division edge cases and computes FPR / FNR.
    Positive class is strictly defined as Class 1 (Attack).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))

    # Confusion matrix
    # Format: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    # False Positive Rate: FP / (FP + TN)
    fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    # False Negative Rate: FN / (FN + TP)
    fnr_val = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # ROC AUC
    roc_auc = None
    roc_data = None
    pr_data = None
    if y_proba is not None:
        # Check if 2D or 1D
        if y_proba.ndim == 2:
            p_attack = y_proba[:, 1]
        else:
            p_attack = y_proba

        # Check if both classes exist in y_true
        if len(np.unique(y_true_arr)) > 1:
            try:
                roc_auc = float(roc_auc_score(y_true_arr, p_attack))
                fpr_arr, tpr_arr, _ = roc_curve(y_true_arr, p_attack)
                roc_data = {
                    "fpr": fpr_arr.tolist(),
                    "tpr": tpr_arr.tolist(),
                }
                prec_arr, rec_arr, _ = precision_recall_curve(y_true_arr, p_attack)
                pr_data = {
                    "precision": prec_arr.tolist(),
                    "recall": rec_arr.tolist(),
                }
            except Exception:
                pass

    # Detailed report
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=["Benign (0)", "Attack (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": cm.tolist(),
        },
        "false_positive_rate": fpr_val,
        "false_negative_rate": fnr_val,
        "roc_curve": roc_data,
        "pr_curve": pr_data,
        "classification_report": report_dict,
        "total_test_samples": len(y_true_arr),
        "actual_benign": tn + fp,
        "actual_attack": fn + tp,
    }


def get_metric_explanations() -> Dict[str, str]:
    """Plain-language explanations of cybersecurity evaluation metrics."""
    return {
        "Accuracy": "Proportion of total network flows classified correctly (both benign and attacks).",
        "Precision": "Out of all flows flagged as attacks by the model, the fraction that were genuine intrusions.",
        "Recall (Detection Rate)": "Out of all actual network intrusions present, the fraction caught by the model.",
        "F1-Score": "Harmonic mean of precision and recall, balancing false alarms against missed attacks.",
        "False Positive Rate (FPR)": "Fraction of benign network activity incorrectly flagged as attacks (false alarms).",
        "False Negative Rate (FNR)": "Fraction of malicious attacks that evaded detection and slipped through as benign.",
        "ROC-AUC": "Area under the Receiver Operating Characteristic curve; measures discriminative capability across all thresholds.",
    }
