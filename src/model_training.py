"""
XGBoost model training, artifact persistence, and feature alignment for XAI-IDS.
"""

import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import json
import xgboost as xgb
import pandas as pd
import numpy as np

from src.config import DEFAULT_XGB_PARAMS, ARTIFACTS_DIR
from src.validation import ModelNotTrainedError


class IDSModelTrainer:
    """
    Manages training, parameter configuration, verification, and safe persistence
    of the XGBoost binary intrusion detection model.
    """

    def __init__(self, hyperparameters: Optional[Dict[str, Any]] = None):
        params = DEFAULT_XGB_PARAMS.copy()
        if hyperparameters:
            params.update(hyperparameters)
        self.hyperparameters = params
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names_: List[str] = []
        self.training_duration_: float = 0.0
        self.training_timestamp_: Optional[str] = None
        self.train_metadata_: Dict[str, Any] = {}

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Trains the XGBClassifier on X_train, y_train.
        Measures training duration and stores feature ordering.
        """
        self.feature_names_ = feature_names or list(X_train.columns)
        
        # Ensure column alignment
        X_aligned = X_train[self.feature_names_]

        self.model = xgb.XGBClassifier(**self.hyperparameters)

        start_time = time.time()
        self.model.fit(X_aligned, y_train)
        self.training_duration_ = time.time() - start_time
        self.training_timestamp_ = time.strftime("%Y-%m-%d %H:%M:%S")

        self.train_metadata_ = {
            "n_train_samples": len(X_train),
            "n_features": len(self.feature_names_),
            "feature_names": self.feature_names_,
            "hyperparameters": self.hyperparameters,
            "training_duration_seconds": round(self.training_duration_, 3),
            "timestamp": self.training_timestamp_,
            "class_distribution": {
                "benign_0": int((y_train == 0).sum()),
                "attack_1": int((y_train == 1).sum()),
            },
        }

        return self.train_metadata_

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generates class predictions (0 or 1). Enforces strict feature alignment."""
        if self.model is None:
            raise ModelNotTrainedError("Model has not been trained yet.")
        X_aligned = X[self.feature_names_]
        return self.model.predict(X_aligned)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generates class probabilities [P(0), P(1)]. Enforces strict feature alignment."""
        if self.model is None:
            raise ModelNotTrainedError("Model has not been trained yet.")
        X_aligned = X[self.feature_names_]
        return self.model.predict_proba(X_aligned)

    def predict_margin(self, X: pd.DataFrame) -> np.ndarray:
        """
        Raw attack-class margin (log-odds) for each row, read directly from the booster
        rather than recomputed as logit(predict_proba), which loses precision when the
        probability saturates near 0 or 1. This is the same scale as TreeExplainer SHAP values.
        """
        if self.model is None:
            raise ModelNotTrainedError("Model has not been trained yet.")
        X_aligned = X[self.feature_names_]
        return np.asarray(self.model.predict(X_aligned, output_margin=True), dtype=float).reshape(-1)

    def save_model_artifact(self, filepath: Optional[Path] = None) -> Path:
        """
        Saves model safely in native XGBoost JSON format.
        Avoids unsafe arbitrary pickle binaries.
        """
        if self.model is None:
            raise ModelNotTrainedError("Cannot save untrained model.")
        
        target_path = filepath or (ARTIFACTS_DIR / "xgboost_ids_model.json")
        self.model.save_model(str(target_path))

        # Save metadata alongside
        meta_path = target_path.with_suffix(".meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.train_metadata_, f, indent=2)

        return target_path

    def load_model_artifact(self, filepath: Optional[Path] = None) -> None:
        """Loads model safely from native XGBoost JSON format."""
        target_path = filepath or (ARTIFACTS_DIR / "xgboost_ids_model.json")
        if not target_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {target_path}")

        meta_path = target_path.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.train_metadata_ = json.load(f)
                self.feature_names_ = self.train_metadata_.get("feature_names", [])
                self.hyperparameters = self.train_metadata_.get("hyperparameters", DEFAULT_XGB_PARAMS)
                self.training_duration_ = self.train_metadata_.get("training_duration_seconds", 0.0)

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(target_path))
