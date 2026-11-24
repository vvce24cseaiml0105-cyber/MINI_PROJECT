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


# ---------------------------------------------------------------- temporal split (Phase 8)
from src.experiment_data import SOURCE_ROW, temporal_partition, prepare_split  # noqa: E402
from src.preprocessing import PreprocessingPipeline  # noqa: E402


def test_source_row_points_at_file_row(csv_file):
    df, _ = build_experiment_dataset(csv_file, random_seed=1, keep_source_row=True)
    raw = pd.read_csv(csv_file)
    for _, r in df.sample(20, random_state=0).iterrows():
        assert raw.iloc[int(r[SOURCE_ROW])][" Flow Duration"] == r["Flow Duration"]
    ssh = df[df["Label"] == "SSH-Patator"]
    assert ssh[SOURCE_ROW].max() < 550          # de-duplicated flows keep their FIRST occurrence


def test_temporal_partition_orders_purges_and_keeps_classes(csv_file):
    df, _ = build_experiment_dataset(csv_file, random_seed=1, keep_source_row=True)
    out, test_mask, info = temporal_partition(df, test_fraction=0.2, gap_fraction=0.1)
    assert SOURCE_ROW not in out.columns and len(out) == len(test_mask)
    for cls, c in info["per_class"].items():
        assert c["n_train"] > 0 and c["n_test"] > 0
        assert c["train_rows"][1] < c["test_rows"][0]               # every test flow is later
        sub = out["Label"] == cls
        assert int((sub & test_mask).sum()) == c["n_test"]
        assert int((sub & ~test_mask).sum()) == c["n_train"]
    ftp = info["per_class"]["FTP-Patator"]
    assert (ftp["n_train"], ftp["n_purged"], ftp["n_test"]) == (28, 4, 8)
    # durations encode file order in this fixture: all FTP test flows come after all FTP train flows
    f = out[out["Label"] == "FTP-Patator"]
    assert f.loc[~test_mask[f.index], "Flow Duration"].max() < f.loc[test_mask[f.index], "Flow Duration"].min()


def test_temporal_partition_rejects_bad_input(csv_file):
    df, _ = build_experiment_dataset(csv_file, random_seed=1)
    with pytest.raises(DatasetValidationError):
        temporal_partition(df)                                       # no SOURCE_ROW
    df, _ = build_experiment_dataset(csv_file, random_seed=1, keep_source_row=True)
    with pytest.raises(DatasetValidationError):
        temporal_partition(df, test_fraction=0.6, gap_fraction=0.5)


def test_fit_transform_split_honours_test_mask_through_row_drops():
    raw = pd.DataFrame({"A": [1, 1, 2, 3, 4, 5, 6, 7], "B": [0, 0, 1, 1, 0, 1, 0, 1],
                        "Label": ["BENIGN", "BENIGN", "X", "BENIGN", "X", "BENIGN", "X", "BENIGN"]})
    mask = np.array([False, False, False, False, False, True, True, True])   # row 1 is a duplicate -> dropped
    split, _ = PreprocessingPipeline(random_seed=0).fit_transform_split(raw, test_mask=mask)
    assert split["split_method"] == "given"
    assert split["X_test"]["A"].tolist() == [5, 6, 7]
    assert split["X_train"]["A"].tolist() == [1, 2, 3, 4]
    with pytest.raises(DatasetValidationError):
        PreprocessingPipeline().fit_transform_split(raw, test_mask=mask[:3])


def test_prepare_split_random_matches_previous_pipeline(csv_file):
    split, _, meta = prepare_split(csv_file, random_seed=5)
    df, _ = build_experiment_dataset(csv_file, random_seed=5)
    old, _ = PreprocessingPipeline(random_seed=5).fit_transform_split(df)
    pd.testing.assert_frame_equal(split["X_test"], old["X_test"])
    assert meta["split"]["method"] == "random"
    t_split, _, t_meta = prepare_split(csv_file, random_seed=5, split="temporal", gap_fraction=0.05)
    assert t_meta["split"]["method"] == "temporal" and t_split["split_method"] == "given"
    assert set(t_split["y_raw_test"]) == {"BENIGN", "FTP-Patator", "SSH-Patator"}
