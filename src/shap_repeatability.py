"""
SHAP repeatability / estimation-noise floor (research plan, Phase 6; RQ5).

RQ5 asks how much observed explanation drift is estimation noise rather than an effect of
the input change. This module measures the noise floor for the explainer actually used:
it explains the SAME inputs repeatedly with a fixed model and explainer configuration and
compares the results with the robustness metrics.

Paths compared for each record:
  repeat   - the same single-row call repeated `n_repeats` times
  batch    - the row explained inside a multi-row batch (the path batch experiments use)
  float32  - the row cast to float32 first (the precision the data are stored in)
  rebuilt  - a freshly constructed explainer for the same model

TreeExplainer computes exact Shapley values for tree ensembles, so the expected floor is
floating-point round-off. If a stochastic explainer (e.g. KernelExplainer) is ever
compared, its background sample, seed and sampling budget must be recorded alongside.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.explainability import SHAPExplainerManager
from src.robustness_metrics import compare_explanations


def repeatability_report(shap_manager: SHAPExplainerManager, X: pd.DataFrame, n_repeats: int = 5,
                         model=None) -> Dict[str, object]:
    """
    Explains every row of X along each path and summarises the worst-case disagreement with
    the first single-row explanation. Returns per-path max |difference| and min ERS / cosine /
    top-5 overlap, plus per-record detail.
    """
    feats = shap_manager.feature_names
    X = X[feats]
    rebuilt = SHAPExplainerManager(model if model is not None else shap_manager.model, feats)
    batch = shap_manager.extract_shap_matrix(X)
    batch32 = shap_manager.extract_shap_matrix(X.astype(np.float32))

    rows = []
    for i in range(len(X)):
        row = X.iloc[i]
        ref = shap_manager.extract_shap_vector_for_sample(row)
        variants = {f"repeat_{r}": shap_manager.extract_shap_vector_for_sample(row) for r in range(n_repeats)}
        variants["batch"] = batch[i]
        variants["float32"] = batch32[i]
        variants["rebuilt"] = rebuilt.extract_shap_vector_for_sample(row)
        for name, vec in variants.items():
            m = compare_explanations(ref, vec)
            rows.append({"row": i, "path": name.split("_")[0], "max_abs_diff": float(np.max(np.abs(ref - vec))),
                         "ers": m["ers"], "cosine": m["cosine"], "top5_overlap": m["top5_overlap"]})
    detail = pd.DataFrame(rows)
    summary = detail.groupby("path").agg(
        max_abs_diff=("max_abs_diff", "max"), min_ers=("ers", "min"),
        min_cosine=("cosine", "min"), min_top5_overlap=("top5_overlap", "min"), n=("row", "size"),
    ).reset_index()
    return {
        "n_records": int(len(X)), "n_repeats": n_repeats,
        "explainer": type(shap_manager.explainer).__name__,
        "expected_value": shap_manager.expected_value_,
        "summary": summary, "detail": detail,
        "noise_floor_ers": float(1.0 - detail["ers"].min()),
    }
