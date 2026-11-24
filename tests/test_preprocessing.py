"""
Unit tests for data preprocessing pipeline in XAI-IDS:
- Binary label conversion
- Missing value handling
- Infinite value handling
- Duplicate feature detection
- Feature order preservation
"""

import pytest
import numpy as np
import pandas as pd

from src.preprocessing import PreprocessingPipeline, detect_duplicate_columns, find_label_column
from src.validation import normalize_column_name


def test_normalize_column_name():
    assert normalize_column_name("  Destination Port  ") == "Destination Port"
    assert normalize_column_name(" Flow   Duration ") == "Flow Duration"
    assert normalize_column_name("Label") == "Label"


def test_find_label_column():
    cols = [" Destination Port", " Flow Duration", " Label "]
    assert find_label_column(cols) == " Label "


def test_binary_label_conversion():
    df = pd.DataFrame({
        "Flow Duration": [100, 200, 300, 400],
        "Label": ["BENIGN", "  benign  ", "FTP-Patator", "SSH-Patator"],
    })
    pipeline = PreprocessingPipeline()
    X, y, y_raw, summary = pipeline.fit_transform(df)

    # 0 for benign, 1 for attack
    assert list(y) == [0, 0, 1, 1]
    assert list(y_raw) == ["BENIGN", "benign", "FTP-Patator", "SSH-Patator"]
    assert summary["class_distribution_binary"]["Benign (0)"] == 2
    assert summary["class_distribution_binary"]["Attack (1)"] == 2


def test_missing_value_handling():
    df = pd.DataFrame({
        "Port": [80, np.nan, 443, 80],
        "Packets": [10, 20, np.nan, 40],
        "Label": ["BENIGN", "BENIGN", "FTP-Patator", "FTP-Patator"],
    })
    pipeline = PreprocessingPipeline(missing_strategy="median")
    X, y, _, _ = pipeline.fit_transform(df)

    assert not X.isna().any().any()
    # Check median was used
    assert X["Port"].iloc[1] == 80.0
    assert X["Packets"].iloc[2] == 20.0


def test_infinite_value_handling():
    df = pd.DataFrame({
        "Flow Bytes/s": [100.0, np.inf, -np.inf, 400.0],
        "Packets": [1, 2, 3, 4],
        "Label": ["BENIGN", "BENIGN", "FTP-Patator", "SSH-Patator"],
    })
    pipeline = PreprocessingPipeline(missing_strategy="median")
    X, y, _, _ = pipeline.fit_transform(df)

    # No infinite or NaN values should remain
    assert not np.isinf(X["Flow Bytes/s"]).any()
    assert not X["Flow Bytes/s"].isna().any()


def test_duplicate_feature_detection_and_removal():
    df = pd.DataFrame({
        "Header_Len": [20, 40, 60, 80],
        "Header_Len.1": [20, 40, 60, 80],  # Duplicate
        "Unique_Col": [1, 2, 3, 4],
        "Label": ["BENIGN", "BENIGN", "FTP-Patator", "SSH-Patator"],
    })
    
    dup_pairs = detect_duplicate_columns(df, exclude_cols=["Label"])
    assert len(dup_pairs) == 1
    assert ("Header_Len", "Header_Len.1") in dup_pairs or ("Header_Len.1", "Header_Len") in dup_pairs

    pipeline = PreprocessingPipeline(remove_duplicate_cols=True)
    X, y, _, summary = pipeline.fit_transform(df)

    assert "Header_Len.1" not in X.columns
    assert "Header_Len" in X.columns
    assert "Header_Len.1" in summary["duplicate_columns_removed"]


def test_feature_order_preservation():
    n = 20
    df = pd.DataFrame({
        "Col_C": [30 + i for i in range(n)],
        "Col_A": [10 + i for i in range(n)],
        "Col_B": [20 + i for i in range(n)],
        "Label": ["BENIGN"] * 10 + ["FTP-Patator"] * 5 + ["SSH-Patator"] * 5,
    })
    pipeline = PreprocessingPipeline(duplicate_row_policy="keep")
    X, y, y_raw, _ = pipeline.fit_transform(df)
    
    assert list(X.columns) == ["Col_C", "Col_A", "Col_B"]
    split_info = pipeline.split_data(X, y, y_raw)
    assert list(split_info["X_train"].columns) == list(X.columns)
    assert list(split_info["X_test"].columns) == list(X.columns)

