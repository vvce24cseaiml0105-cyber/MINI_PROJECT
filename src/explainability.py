"""
SHAP TreeExplainer integration and explanation extraction for XAI-IDS.
Safely handles varying SHAP version output formats (1D, 2D, 3D) and targets the Attack class.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import shap
import numpy as np
import pandas as pd

from src.validation import ModelNotTrainedError, ERSError


class SHAPExplainerManager:
    """
    Manages SHAP TreeExplainer lifecycle, caching, and defensive extraction
    of local and global feature attributions for binary classification.
    """

    def __init__(self, model, feature_names: List[str]):
        if model is None:
            raise ModelNotTrainedError("Cannot initialize SHAP explainer without a trained model.")
        self.model = model
        self.feature_names = list(feature_names)
        self.explainer = shap.TreeExplainer(self.model)
        self._explanation_cache: Dict[str, np.ndarray] = {}
        # With shap 0.53 + xgboost 3.x, TreeExplainer.expected_value is only logit(base_score)
        # until the first shap_values() call, after which it becomes the true mean margin.
        # Run one throwaway explanation so expected_value_ is the value SHAP values sum against.
        self.explainer.shap_values(pd.DataFrame(np.zeros((1, len(self.feature_names))),
                                                columns=self.feature_names))
        self.expected_value_ = self._extract_expected_value()

    def _extract_expected_value(self) -> float:
        """Extracts scalar expected value for the positive (Attack) class."""
        ev = self.explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            if len(ev) == 2:
                return float(ev[1])
            return float(ev[0])
        return float(ev)

    def extract_shap_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        """
        SHAP values for every row of `frame` in one call: array of shape (n_rows, n_features)
        for the Attack class. TreeExplainer is exact and row-independent, so each row equals
        extract_shap_vector_for_sample on that row.
        """
        X = frame[self.feature_names]
        if len(X) == 0:
            return np.empty((0, len(self.feature_names)))
        raw = self.explainer.shap_values(X)
        if isinstance(raw, list):
            arr = np.asarray(raw[1] if len(raw) >= 2 else raw[0])
        elif isinstance(raw, np.ndarray) and raw.ndim == 3:
            arr = raw[:, :, 1] if raw.shape[2] >= 2 else raw[:, :, 0]
        else:
            arr = np.asarray(raw)
        arr = np.asarray(arr, dtype=float).reshape(len(X), -1)
        if arr.shape[1] != len(self.feature_names):
            raise ERSError(f"SHAP matrix width {arr.shape[1]} != {len(self.feature_names)} features")
        return arr

    def extract_shap_vector_for_sample(
        self,
        sample: Union[pd.Series, pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """
        Computes the SHAP explanation vector for a single sample.
        Defensively handles:
        - Series or 1-row DataFrame
        - 2D (1, n_features) or 3D (1, n_features, 2) or list of arrays
        Guarantees returning a 1D numpy array of shape (n_features,) for Class 1 (Attack).
        """
        # Prepare 2D DataFrame with aligned column names
        if isinstance(sample, pd.Series):
            df_sample = pd.DataFrame([sample])[self.feature_names]
        elif isinstance(sample, pd.DataFrame):
            df_sample = sample[self.feature_names].iloc[[0]]
        else:
            arr = np.asarray(sample)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            df_sample = pd.DataFrame(arr, columns=self.feature_names)

        raw_shap = self.explainer.shap_values(df_sample)

        # Defensive format extraction:
        # Case A: list of arrays (e.g. [class_0_shap, class_1_shap])
        if isinstance(raw_shap, list):
            if len(raw_shap) >= 2:
                vec = np.asarray(raw_shap[1])[0]
            else:
                vec = np.asarray(raw_shap[0])[0]
        # Case B: 3D array (n_samples, n_features, n_classes)
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            if raw_shap.shape[2] >= 2:
                vec = raw_shap[0, :, 1]
            else:
                vec = raw_shap[0, :, 0]
        # Case C: 2D array (n_samples, n_features) - single output margin
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 2:
            vec = raw_shap[0]
        # Case D: 1D array
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 1:
            vec = raw_shap
        else:
            raise ERSError(f"Unrecognized SHAP output structure of type {type(raw_shap)}")

        vec = np.asarray(vec, dtype=float)
        if len(vec) != len(self.feature_names):
            raise ERSError(
                f"SHAP vector dimension mismatch: expected {len(self.feature_names)}, got {len(vec)}"
            )

        return vec

    def additivity_gap(self, sample: Union[pd.Series, pd.DataFrame, np.ndarray], model_margin: float) -> float:
        """
        |sum(SHAP) + expected_value - model margin| for one sample. TreeExplainer is exact,
        so this should be at floating-point level (~1e-5 for float32 models); a larger gap
        means the explanation does not describe the model output it claims to.
        """
        vec = self.extract_shap_vector_for_sample(sample)
        return float(abs(vec.sum() + self.expected_value_ - float(model_margin)))

    def explain_instance(
        self,
        sample: Union[pd.Series, pd.DataFrame],
        record_id: Optional[Union[int, str]] = None,
    ) -> Dict[str, Any]:
        """
        Generates comprehensive local explanation data for a single network flow.
        """
        cache_key = str(record_id) if record_id is not None else None
        if cache_key and cache_key in self._explanation_cache:
            shap_vec = self._explanation_cache[cache_key]
        else:
            shap_vec = self.extract_shap_vector_for_sample(sample)
            if cache_key:
                self._explanation_cache[cache_key] = shap_vec

        # Extract original feature values
        if isinstance(sample, pd.DataFrame):
            s_series = sample.iloc[0]
        else:
            s_series = sample

        feat_values = {f: float(s_series[f]) for f in self.feature_names}

        # Build feature contribution items
        contributions = []
        for name, val, phi in zip(self.feature_names, s_series[self.feature_names], shap_vec):
            contributions.append({
                "feature": name,
                "value": float(val),
                "shap_value": float(phi),
                "abs_shap": abs(float(phi)),
                "direction": "Pushes toward Attack" if phi > 0 else "Pushes toward Benign",
            })

        # Sort by absolute SHAP impact
        contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

        return {
            "record_id": record_id,
            "shap_vector": shap_vec,
            "expected_value": self.expected_value_,
            "feature_names": self.feature_names,
            "feature_values": feat_values,
            "contributions": contributions,
            "top_positive": [c for c in contributions if c["shap_value"] > 0][:5],
            "top_negative": [c for c in contributions if c["shap_value"] < 0][:5],
            "sum_shap": float(np.sum(shap_vec)),
            "output_scale": "raw margin (log-odds)",
        }

    def compute_global_feature_importance(
        self,
        X_sample: pd.DataFrame,
        max_samples: int = 200,
    ) -> pd.DataFrame:
        """
        Calculates mean absolute SHAP value across a representative sample of test records.
        """
        X_eval = X_sample[self.feature_names]
        if len(X_eval) > max_samples:
            X_eval = X_eval.sample(n=max_samples, random_state=42)

        raw_shap = self.explainer.shap_values(X_eval)
        if isinstance(raw_shap, list):
            arr = np.asarray(raw_shap[1]) if len(raw_shap) >= 2 else np.asarray(raw_shap[0])
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            arr = raw_shap[:, :, 1] if raw_shap.shape[2] >= 2 else raw_shap[:, :, 0]
        else:
            arr = np.asarray(raw_shap)

        mean_abs = np.mean(np.abs(arr), axis=0)
        
        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs,
        }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

        return importance_df
