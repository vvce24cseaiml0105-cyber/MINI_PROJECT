"""Tests for the documented class-balanced experiment dataset."""

import numpy as np
import pandas as pd
import pytest

from src.experiment_data import build_experiment_dataset
from src.validation import DatasetValidationError


@pytest.fixture
def csv_file(tmp_path):
    rng = np.random.RandomState(0)
    rows = []
    for i in range(500):
        rows.append({" Destination Port": 80, " Flow Duration": i, " Label": "BENIGN"})
    for i in range(40):
        rows.append({" Destination Port": 21, " Flow Duration": 10_000 + i, " Label": "FTP-Patator"})
    for i in range(20):  # 10 unique SSH flows, each duplicated
        rows.append({" Destination Port": 22, " Flow Duration": 20_000 + i % 10, " Label": "SSH-Patator"})
    path = tmp_path / "day.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_dedup_then_keep_all_attacks_and_balance_benign(csv_file):
    df, meta = build_experiment_dataset(csv_file, benign_ratio=1.0, random_seed=1)
    counts = df["Label"].value_counts().to_dict()
    assert counts == {"FTP-Patator": 40, "SSH-Patator": 10, "BENIGN": 50}
    assert meta["unique_rows_per_class"]["SSH-Patator"] == 10
    assert meta["rows_per_class_in_file"]["SSH-Patator"] == 20
    assert meta["attack_share"] == pytest.approx(0.5)
    assert not df.duplicated().any()
    assert list(df.columns) == ["Destination Port", "Flow Duration", "Label"]


def test_ratio_cap_and_reproducibility(csv_file):
    df, meta = build_experiment_dataset(csv_file, benign_ratio=2.0, attack_cap=5, random_seed=3)
    assert meta["sampled_per_class"] == {"FTP-Patator": 5, "SSH-Patator": 5, "BENIGN": 20}
    df2, _ = build_experiment_dataset(csv_file, benign_ratio=2.0, attack_cap=5, random_seed=3)
    pd.testing.assert_frame_equal(df, df2)


def test_conflicting_labels_reported(tmp_path):
    rows = [{"A": 1, "Label": "BENIGN"}, {"A": 1, "Label": "FTP-Patator"}, {"A": 2, "Label": "BENIGN"}]
    path = tmp_path / "c.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    _, meta = build_experiment_dataset(path)
    assert meta["feature_vectors_with_conflicting_labels"] == 2


def test_invalid_inputs(csv_file, tmp_path):
    with pytest.raises(DatasetValidationError):
        build_experiment_dataset(csv_file, benign_ratio=0)
    path = tmp_path / "benign_only.csv"
    pd.DataFrame([{"A": 1, "Label": "BENIGN"}]).to_csv(path, index=False)
    with pytest.raises(DatasetValidationError):
        build_experiment_dataset(path)
