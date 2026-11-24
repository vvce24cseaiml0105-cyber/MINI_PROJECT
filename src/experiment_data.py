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
from src.config import BENIGN_LABELS

DEFAULT_BENIGN_RATIO = 1.0


def build_experiment_dataset(
    csv_path,
    benign_ratio: float = DEFAULT_BENIGN_RATIO,
    attack_cap: Optional[int] = None,
    random_seed: int = 42,
    label_col: str = "Label",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Builds the class-balanced, de-duplicated experiment dataset. Returns (df, metadata)."""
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
    dedup = raw.drop_duplicates().reset_index(drop=True)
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

    df = pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)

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
