"""
Documented, reproducible experiment dataset construction for XAI-IDS.

Why not a uniform random sample: a uniform 10,000-row sample of Tuesday contains ~2.6%
attack flows, which leaves only ~25 test records per attack class for attack-wise analysis.

Protocol (every step is recorded in the returned metadata):
  1. Load every row of the CSV (all classes).
  2. Normalise column names and labels; remove exact duplicate rows (features + label).
     Duplicates are removed BEFORE sampling so they cannot straddle train and test, and so
     the requested class ratio holds after the pipeline's own de-duplication.
  3. Check that no feature vector appears under two different labels (reported).
  4. Keep every unique flow of each non-benign class (or up to `attack_cap` per class).
  5. Draw unique BENIGN flows uniformly at random: `benign_ratio` x the total attack count.
  6. Shuffle with the seed.

This changes the class balance relative to real traffic on purpose (to give each attack
class enough records for robustness analysis). Classifier metrics on this sample therefore
do not describe deployment-time precision/recall under realistic base rates.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_loader import _shrink
from src.validation import normalize_column_name, DatasetValidationError
from src.config import BENIGN_LABELS, DEFAULT_TEST_SIZE

DEFAULT_BENIGN_RATIO = 1.0
SOURCE_ROW = "_source_row"          # file row position; only present with keep_source_row=True
SPLIT_RANDOM, SPLIT_TEMPORAL = "random", "temporal"


def build_experiment_dataset(
    csv_path,
    benign_ratio: float = DEFAULT_BENIGN_RATIO,
    attack_cap: Optional[int] = None,
    random_seed: int = 42,
    label_col: str = "Label",
    keep_source_row: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Builds the class-balanced, de-duplicated experiment dataset. Returns (df, metadata).

    keep_source_row: add a SOURCE_ROW column holding each flow's row position in the file
    (first occurrence for de-duplicated flows). The CSV has no timestamp; row order follows
    flow export order, so this is the time proxy used by temporal_partition. The column must
    be removed before modelling (temporal_partition does this).
    """
    if benign_ratio <= 0:
        raise DatasetValidationError("benign_ratio must be positive.")
    path = Path(csv_path)
    raw = pd.read_csv(path, encoding="latin-1", low_memory=False, na_values=["NaN", "nan", ""])
    raw.columns = [normalize_column_name(c) for c in raw.columns]
    if label_col not in raw.columns:
        raise DatasetValidationError(f"Label column '{label_col}' not found in {path.name}.")
    raw[label_col] = raw[label_col].astype(str).str.strip()
    raw = _shrink(raw)

    rows_per_class = raw[label_col].value_counts().to_dict()
    dedup = raw.drop_duplicates()
    source_row = dedup.index.to_numpy()          # raw index = row position in the file
    dedup = dedup.reset_index(drop=True)
    unique_per_class = dedup[label_col].value_counts().to_dict()

    features = dedup.drop(columns=[label_col])
    feat_dup = features.duplicated(keep=False)
    conflicting = int(feat_dup.sum()) if feat_dup.any() else 0   # same features, different labels

    is_benign = dedup[label_col].str.lower().isin(BENIGN_LABELS)
    rng = np.random.RandomState(random_seed)

    parts = []
    attack_kept: Dict[str, int] = {}
    for cls, grp in dedup[~is_benign].groupby(label_col, sort=True):
        if attack_cap is not None and len(grp) > attack_cap:
            grp = grp.sample(n=attack_cap, random_state=rng)
        parts.append(grp)
        attack_kept[cls] = len(grp)
    n_attack = sum(attack_kept.values())

    benign_pool = dedup[is_benign]
    n_benign = min(len(benign_pool), int(round(benign_ratio * n_attack)))
    if n_attack == 0:
        raise DatasetValidationError("No attack flows found; a class-balanced sample needs at least one.")
    parts.append(benign_pool.sample(n=n_benign, random_state=rng))

    df = pd.concat(parts).sample(frac=1.0, random_state=rng)
    if keep_source_row:
        df[SOURCE_ROW] = source_row[df.index.to_numpy()]
    df = df.reset_index(drop=True)

    metadata = {
        "source_file": path.name,
        "protocol": "dedup -> all unique attack flows -> unique BENIGN at benign_ratio x attacks -> shuffle",
        "random_seed": random_seed,
        "benign_ratio": benign_ratio,
        "attack_cap": attack_cap,
        "rows_in_file": int(len(raw)),
        "rows_per_class_in_file": {k: int(v) for k, v in rows_per_class.items()},
        "unique_rows_per_class": {k: int(v) for k, v in unique_per_class.items()},
        "feature_vectors_with_conflicting_labels": conflicting,
        "sampled_per_class": {**{k: int(v) for k, v in attack_kept.items()}, "BENIGN": int(n_benign)},
        "sampled_total": int(len(df)),
        "attack_share": float(n_attack / len(df)),
        "note": "Class balance is altered on purpose; classifier metrics do not reflect real base rates.",
    }
    return df, metadata


def temporal_partition(
    df: pd.DataFrame,
    test_fraction: float = DEFAULT_TEST_SIZE,
    gap_fraction: float = 0.05,
    label_col: str = "Label",
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
    """
    Blocked temporal split within each class, by file row position (SOURCE_ROW).

    For every class the flows are ordered by position: the earliest (1 - test - gap) share
    goes to training, the next `gap_fraction` is PURGED (dropped from both partitions, so
    flows from the same burst straddling the boundary cannot sit on both sides), and the
    latest `test_fraction` is the test set. Splitting per class keeps every class in both
    partitions even though attacks occupy short episodes (on Tuesday FTP-Patator lies in
    the first ~15% of rows, SSH-Patator later).

    Returns (df without purged rows and without SOURCE_ROW, boolean test mask aligned with
    it, info dict with per-class counts and position ranges).
    """
    if SOURCE_ROW not in df.columns:
        raise DatasetValidationError("temporal_partition needs build_experiment_dataset(..., keep_source_row=True).")
    if not (0 < test_fraction < 1) or gap_fraction < 0 or test_fraction + gap_fraction >= 1:
        raise DatasetValidationError("Need 0 < test_fraction, gap_fraction >= 0, test + gap < 1.")
    role = np.empty(len(df), dtype=object)
    info: Dict[str, Any] = {"method": SPLIT_TEMPORAL, "time_proxy": "file row position",
                            "test_fraction": test_fraction, "gap_fraction": gap_fraction, "per_class": {}}
    for cls, grp in df.groupby(label_col, sort=True):
        order = grp.sort_values(SOURCE_ROW).index.to_numpy()
        n = len(order)
        n_test = int(round(test_fraction * n))
        n_gap = int(round(gap_fraction * n))
        n_train = n - n_test - n_gap
        if n_train < 1 or n_test < 1:
            raise DatasetValidationError(f"Class '{cls}' has too few flows ({n}) for a temporal split.")
        role[order[:n_train]] = "train"
        role[order[n_train:n_train + n_gap]] = "purged"
        role[order[n_train + n_gap:]] = "test"
        pos = df.loc[order, SOURCE_ROW].to_numpy()
        info["per_class"][cls] = {
            "n_train": int(n_train), "n_purged": int(n_gap), "n_test": int(n_test),
            "train_rows": [int(pos[0]), int(pos[n_train - 1])],
            "test_rows": [int(pos[n_train + n_gap]), int(pos[-1])],
        }
    keep = role != "purged"
    out = df.loc[keep].drop(columns=[SOURCE_ROW]).reset_index(drop=True)
    return out, (role[keep] == "test"), info


def prepare_split(
    csv_path,
    random_seed: int = 42,
    split: str = SPLIT_RANDOM,
    benign_ratio: float = DEFAULT_BENIGN_RATIO,
    test_fraction: float = DEFAULT_TEST_SIZE,
    gap_fraction: float = 0.05,
    attack_cap: Optional[int] = None,
):
    """
    Dataset + leakage-free preprocessing in one call, shared by the experiment scripts.
    Returns (split_dict, preprocessing_summary, sampling_metadata).
    """
    from src.preprocessing import PreprocessingPipeline   # local import: avoids a cycle at import time
    if split not in (SPLIT_RANDOM, SPLIT_TEMPORAL):
        raise DatasetValidationError(f"Unknown split '{split}'.")
    df, sampling = build_experiment_dataset(csv_path, benign_ratio=benign_ratio, random_seed=random_seed,
                                            attack_cap=attack_cap, keep_source_row=(split == SPLIT_TEMPORAL))
    pipe = PreprocessingPipeline(random_seed=random_seed, test_size=test_fraction)
    if split == SPLIT_TEMPORAL:
        df, test_mask, info = temporal_partition(df, test_fraction=test_fraction, gap_fraction=gap_fraction)
        sampling = {**sampling, "split": info}
        split_data, prep = pipe.fit_transform_split(df, test_mask=test_mask)
    else:
        sampling = {**sampling, "split": {"method": SPLIT_RANDOM, "test_fraction": test_fraction, "stratified": True}}
        split_data, prep = pipe.fit_transform_split(df)
    return split_data, prep, sampling
