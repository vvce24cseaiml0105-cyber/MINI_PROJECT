"""
Configuration and constants for XAI-IDS research prototype.
"""

from pathlib import Path
from typing import Dict, Any, List

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure directories exist
for directory in [DATA_DIR, ARTIFACTS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ERS Configuration
ERS_FORMULA_VERSION = "v1.0-normalised-symmetric-l1"
ERS_DEFINITION_TITLE = "Operational ERS Definition — Normalised SHAP Explanation Similarity"

# Confidence-preservation tolerances on |P'(attack) - P(attack)| (research plan, Phase 2).
# predict_proba outputs are treated as model scores, not calibrated probabilities.
CONFIDENCE_TOLERANCES = (0.01, 0.02, 0.05)

# Tolerances on |margin' - margin|, the raw attack log-odds (same scale as TreeExplainer SHAP).
# Added because predict_proba saturates near 0/1 for this model, so probability tolerances
# barely discriminate (pilot on Tuesday test candidates: >=98.5% of label-kept candidates
# pass 0.01). Round values; that pilot showed ~71% / 87% / 98.5% passing 0.1 / 0.25 / 0.5.
# Final experiments should re-check this on training records, not the evaluation set.
MARGIN_TOLERANCES = (0.1, 0.25, 0.5)

# Key features identified in the research synopsis for targeted perturbation analysis
SYNOPSIS_KEY_FEATURES = [
    "Destination Port",
    "Fwd PSH Flags",
    "URG Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
]

# Key attack categories highlighted in synopsis
SYNOPSIS_KEY_ATTACKS = [
    "FTP-Patator",
    "SSH-Patator",
]

# Standard benign labels
BENIGN_LABELS = {"benign", "normal", "0"}

# Default XGBoost Hyperparameters
DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "eval_metric": "logloss",
    "tree_method": "hist",
}

# Train/Test Split Defaults
DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_SEED = 42

# Domain constraints for known network flow features
FEATURE_CONSTRAINTS: Dict[str, Dict[str, Any]] = {
    "destination_port": {
        "type": "integer",
        "min": 0,
        "max": 65535,
        "description": "TCP/UDP Destination Port (0-65535)",
    },
    "fwd_psh_flags": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "Forward PSH TCP Flag (0 or 1)",
    },
    "bwd_psh_flags": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "Backward PSH TCP Flag (0 or 1)",
    },
    "fwd_urg_flags": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "Forward URG TCP Flag (0 or 1)",
    },
    "bwd_urg_flags": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "Backward URG TCP Flag (0 or 1)",
    },
    "fin_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "FIN TCP Flag Count (0 or 1)",
    },
    "syn_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "SYN TCP Flag Count (0 or 1)",
    },
    "rst_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "RST TCP Flag Count (0 or 1)",
    },
    "psh_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "PSH TCP Flag Count (0 or 1)",
    },
    "ack_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "ACK TCP Flag Count (0 or 1)",
    },
    "urg_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "URG TCP Flag Count (0 or 1)",
    },
    "cwe_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "CWE TCP Flag Count (0 or 1)",
    },
    "ece_flag_count": {
        "type": "binary",
        "min": 0,
        "max": 1,
        "description": "ECE TCP Flag Count (0 or 1)",
    },
    "flow_duration": {
        "type": "integer",
        "min": 0,
        "description": "Flow duration in microseconds (non-negative integer)",
    },
    "total_fwd_packets": {
        "type": "integer",
        "min": 0,
        "description": "Forward packet count (non-negative integer)",
    },
    "total_backward_packets": {
        "type": "integer",
        "min": 0,
        "description": "Backward packet count (non-negative integer)",
    },
}

# Theme Palette (Cybersecurity Research Dark Theme)
PALETTE = {
    "bg_main": "#0B1120",
    "bg_card": "#1E293B",
    "bg_sidebar": "#0F172A",
    "accent_cyan": "#06B6D4",
    "accent_blue": "#3B82F6",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "border": "#334155",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}
