"""
Data preprocessing pipeline for CICIDS2017 in XAI-IDS.
Handles column normalization, missing/infinite values, duplicate records,
duplicate feature columns, binary target encoding, and stratified splitting without leakage.
"""

from typing import List, Dict, Any, Optional, Tuple, Set
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.validation import normalize_column_name, DatasetValidationError
from src.config import BENIGN_LABELS, DEFAULT_TEST_SIZE, DEFAULT_RANDOM_SEED


# Potential leakage-prone identifier columns that should not be used as classification features
LEAKAGE_COLUMNS = {
    "flow id", "flow_id", "source ip", "source_ip", "src ip", "src_ip",
    "destination ip", "destination_ip", "dst ip", "dst_ip",
    "timestamp", "time stamp", "date", "unnamed: 0"
}


def find_label_column(columns: List[str]) -> Optional[str]:
    """Finds the ground truth target label column regardless of leading/trailing spaces."""
    for col in columns:
        cleaned = normalize_column_name(col).lower()
        if cleaned in ("label", "class", "target", "attack_type"):
            return col
    return None


def detect_duplicate_columns(df: pd.DataFrame, exclude_cols: Optional[List[str]] = None) -> List[Tuple[str, str]]:
    """
    Identifies pairs of feature columns that are mathematically identical.
    Excludes specified columns (e.g. target label).
    """
    exclude = set(exclude_cols or [])
    cols = [c for c in df.columns if c not in exclude]
    duplicate_pairs = []
    
    # Fast check on sample if df has many rows
    sample_df = df[cols].iloc[:1000] if len(df) > 1000 else df[cols]
    
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            try:
                if (sample_df[c1] == sample_df[c2]).all():
                    if (df[c1] == df[c2]).all():
                        duplicate_pairs.append((c1, c2))
            except Exception:
                pass
                
    return duplicate_pairs


class PreprocessingPipeline:
    """
    Encapsulates preprocessing operations, ensuring that state (imputation medians,
    feature lists, drop policies) is recorded and applied strictly without data leakage.
    """

    def __init__(
        self,
        duplicate_row_policy: str = "drop",  # "drop" or "keep"
        remove_duplicate_cols: bool = True,
        remove_leakage_cols: bool = True,
        missing_strategy: str = "median",  # "drop_rows", "median", "mean", "zero"
        test_size: float = DEFAULT_TEST_SIZE,
        random_seed: int = DEFAULT_RANDOM_SEED,
    ):
        self.duplicate_row_policy = duplicate_row_policy
        self.remove_duplicate_cols = remove_duplicate_cols
        self.remove_leakage_cols = remove_leakage_cols
        self.missing_strategy = missing_strategy
        self.test_size = test_size
        self.random_seed = random_seed

        # Pipeline state
        self.feature_names_: List[str] = []
        self.column_name_map_: Dict[str, str] = {}
        self.imputation_values_: Dict[str, float] = {}
        self.label_col_name_: Optional[str] = None
        self.dropped_duplicate_cols_: List[str] = []
        self.dropped_leakage_cols_: List[str] = []
        self.preprocessing_summary_: Dict[str, Any] = {}

    def fit_transform(
        self, 
        raw_df: pd.DataFrame, 
        label_col: Optional[str] = None,
        custom_attack_mapping: Optional[Dict[str, int]] = None,
        defer_fitted_steps: bool = False,
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
        """
        Executes complete preprocessing on the provided dataframe.

        NOTE: when called directly (defer_fitted_steps=False), duplicate-column detection
        and mean/median imputation are learned from ALL rows, including rows that will later
        form the test set. For leakage-free experiments use fit_transform_split(), which
        defers those data-dependent steps until after the train/test split.

        Returns:
            X (features DataFrame)
            y (binary target Series: 0=benign, 1=attack)
            y_raw (original attack category Series: e.g. "FTP-Patator", "BENIGN")
            summary (dictionary of actions taken)
        """
        initial_rows = len(raw_df)
        initial_cols = len(raw_df.columns)

        # 1. Normalize Column Names
        normalized_df = raw_df.copy()
        col_map = {}
        new_cols = []
        for col in raw_df.columns:
            clean_col = normalize_column_name(col)
            col_map[col] = clean_col
            new_cols.append(clean_col)
        normalized_df.columns = new_cols
        self.column_name_map_ = col_map

        # 2. Locate Target Label Column
        if label_col is not None:
            resolved_label = normalize_column_name(label_col)
        else:
            resolved_label = find_label_column(list(normalized_df.columns))

        if resolved_label is None or resolved_label not in normalized_df.columns:
            raise DatasetValidationError(
                f"Label column not identified. Available columns: {list(normalized_df.columns)[:10]}..."
            )
        self.label_col_name_ = resolved_label

        # 3. Separate Label and Preserve Raw Attack Series
        y_raw = normalized_df[resolved_label].astype(str).str.strip()
        df_features = normalized_df.drop(columns=[resolved_label])

        # 4. Handle Duplicate Rows
        rows_before_dup = len(df_features)
        kept_rows = np.arange(len(df_features))      # positions in raw_df that survive cleaning
        dup_row_mask = df_features.duplicated()
        num_dup_rows = int(dup_row_mask.sum())
        
        if self.duplicate_row_policy == "drop" and num_dup_rows > 0:
            df_features = df_features.loc[~dup_row_mask].reset_index(drop=True)
            y_raw = y_raw.loc[~dup_row_mask].reset_index(drop=True)
            kept_rows = kept_rows[~dup_row_mask.to_numpy()]
        else:
            df_features = df_features.reset_index(drop=True)
            y_raw = y_raw.reset_index(drop=True)

        rows_after_dup = len(df_features)

        # 5. Handle Leakage Columns
        self.dropped_leakage_cols_ = []
        if self.remove_leakage_cols:
            for col in list(df_features.columns):
                if col.lower() in LEAKAGE_COLUMNS or any(l in col.lower() for l in ["flow id", "timestamp"]):
                    self.dropped_leakage_cols_.append(col)
            if self.dropped_leakage_cols_:
                df_features = df_features.drop(columns=self.dropped_leakage_cols_)

        # 6. Detect and Remove Duplicate Feature Columns
        self.dropped_duplicate_cols_ = []
        if self.remove_duplicate_cols and not defer_fitted_steps:
            dup_col_pairs = detect_duplicate_columns(df_features)
            for c1, c2 in dup_col_pairs:
                if c2 in df_features.columns:
                    self.dropped_duplicate_cols_.append(c2)
            if self.dropped_duplicate_cols_:
                df_features = df_features.drop(columns=self.dropped_duplicate_cols_)

        # 7. Convert Infinite Values to NaN
        # Check both positive and negative infinity
        for col in df_features.columns:
            if pd.api.types.is_numeric_dtype(df_features[col]):
                df_features[col] = df_features[col].replace([np.inf, -np.inf], np.nan)

        # 8. Handle Missing Values
        rows_before_missing = len(df_features)
        if self.missing_strategy == "drop_rows":
            has_nan = df_features.isna().any(axis=1)
            num_dropped_missing = int(has_nan.sum())
            df_features = df_features.loc[~has_nan].reset_index(drop=True)
            y_raw = y_raw.loc[~has_nan].reset_index(drop=True)
            kept_rows = kept_rows[~has_nan.to_numpy()]
        elif defer_fitted_steps:
            # Imputation values are learned from the training partition in fit_transform_split()
            self.imputation_values_ = {}
        else:
            # Impute per column
            self.imputation_values_ = {}
            for col in df_features.columns:
                if pd.api.types.is_numeric_dtype(df_features[col]):
                    if self.missing_strategy == "mean":
                        val = float(df_features[col].mean())
                    elif self.missing_strategy == "zero":
                        val = 0.0
                    else:  # default median
                        val = float(df_features[col].median())
                    if np.isnan(val):
                        val = 0.0
                    self.imputation_values_[col] = val
                    df_features[col] = df_features[col].fillna(val)
                else:
                    # Non-numeric imputation
                    mode_val = df_features[col].mode().iloc[0] if len(df_features[col].mode()) > 0 else "unknown"
                    df_features[col] = df_features[col].fillna(mode_val)

        # 9. Ensure all features are numeric (coerce any lingering object/string columns)
        non_numeric_cols = []
        for col in df_features.columns:
            if not pd.api.types.is_numeric_dtype(df_features[col]):
                non_numeric_cols.append(col)
                # Try numeric conversion
                df_features[col] = pd.to_numeric(df_features[col], errors='coerce').fillna(0.0)

        # 10. Map Target Labels to Binary (0 = Benign, 1 = Attack)
        # Recognise benign variants
        y_binary = pd.Series(index=y_raw.index, dtype=int)
        raw_unique = list(y_raw.unique())
        
        unknown_labels = []
        for label_val in raw_unique:
            label_clean = str(label_val).strip()
            if custom_attack_mapping and label_clean in custom_attack_mapping:
                y_binary[y_raw == label_val] = custom_attack_mapping[label_clean]
            elif label_clean.lower() in BENIGN_LABELS:
                y_binary[y_raw == label_val] = 0
            else:
                # Attack category
                y_binary[y_raw == label_val] = 1

        self.feature_names_ = list(df_features.columns)
        self.kept_rows_ = kept_rows

        # Compile comprehensive Preprocessing Summary
        class_dist = y_binary.value_counts().to_dict()
        raw_attack_dist = y_raw.value_counts().to_dict()

        summary = {
            "initial_rows": initial_rows,
            "final_rows": len(df_features),
            "rows_removed": initial_rows - len(df_features),
            "initial_columns": initial_cols,
            "final_features": len(self.feature_names_),
            "label_column": resolved_label,
            "duplicate_rows_policy": self.duplicate_row_policy,
            "duplicate_rows_detected": num_dup_rows,
            "duplicate_columns_removed": self.dropped_duplicate_cols_,
            "leakage_columns_removed": self.dropped_leakage_cols_,
            "missing_handling_strategy": self.missing_strategy,
            "coerced_non_numeric_columns": non_numeric_cols,
            "class_distribution_binary": {
                "Benign (0)": int(class_dist.get(0, 0)),
                "Attack (1)": int(class_dist.get(1, 0)),
            },
            "raw_attack_distribution": {k: int(v) for k, v in raw_attack_dist.items()},
        }
        self.preprocessing_summary_ = summary

        return df_features, y_binary, y_raw, summary

    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        y_raw: pd.Series,
        test_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Performs stratified train/test split with no leakage.

        test_mask: optional boolean array aligned with the rows of X. When given, it defines
        the partition (e.g. a temporal split) and no random split is drawn.
        """
        if test_mask is not None:
            m = np.asarray(test_mask, dtype=bool)
            if len(m) != len(X):
                raise DatasetValidationError(f"test_mask has {len(m)} entries for {len(X)} rows.")
            if m.all() or not m.any():
                raise DatasetValidationError("test_mask must put rows in both partitions.")
            pick = lambda obj, sel: obj.loc[sel].reset_index(drop=True)  # noqa: E731
            return {
                "X_train": pick(X, ~m), "X_test": pick(X, m),
                "y_train": pick(y, ~m), "y_test": pick(y, m),
                "y_raw_train": pick(y_raw, ~m), "y_raw_test": pick(y_raw, m),
                "stratified": False, "split_method": "given",
                "test_size": float(m.mean()), "random_seed": self.random_seed,
                "n_train": int((~m).sum()), "n_test": int(m.sum()),
                "n_features": len(X.columns), "feature_names": list(X.columns),
            }
        # Stratify if at least 2 samples per class exist and test partition will have >= n_classes
        can_stratify = True
        min_class_count = y.value_counts().min()
        n_classes = len(y.unique())
        test_n = int(np.ceil(len(y) * self.test_size)) if isinstance(self.test_size, float) else self.test_size
        if min_class_count < 2 or test_n < n_classes:
            can_stratify = False

        stratify_arg = y if can_stratify else None

        X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = train_test_split(
            X,
            y,
            y_raw,
            test_size=self.test_size,
            random_state=self.random_seed,
            stratify=stratify_arg,
        )

        # Reset indices cleanly
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)
        y_raw_train = y_raw_train.reset_index(drop=True)
        y_raw_test = y_raw_test.reset_index(drop=True)

        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_raw_train": y_raw_train,
            "y_raw_test": y_raw_test,
            "stratified": can_stratify,
            "split_method": "random",
            "test_size": self.test_size,
            "random_seed": self.random_seed,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": len(X.columns),
            "feature_names": list(X.columns),
        }

    def fit_transform_split(
        self,
        raw_df: pd.DataFrame,
        label_col: Optional[str] = None,
        custom_attack_mapping: Optional[Dict[str, int]] = None,
        test_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Leakage-free preprocessing: row-level cleaning, then the stratified split, then
        data-dependent steps (duplicate-column detection, mean/median imputation) learned
        from the TRAINING partition only and applied unchanged to the test partition.

        Duplicate rows are removed before splitting, so identical flows cannot appear in
        both partitions.

        test_mask: optional boolean array aligned with the rows of raw_df that fixes the
        partition (True = test), e.g. from experiment_data.temporal_partition. Rows removed
        during cleaning are dropped from the mask accordingly.

        Returns (split_data, summary).
        """
        X, y, y_raw, summary = self.fit_transform(
            raw_df, label_col=label_col, custom_attack_mapping=custom_attack_mapping,
            defer_fitted_steps=True,
        )
        if test_mask is not None:
            tm = np.asarray(test_mask, dtype=bool)
            if len(tm) != len(raw_df):
                raise DatasetValidationError(f"test_mask has {len(tm)} entries for {len(raw_df)} rows.")
            split = self.split_data(X, y, y_raw, test_mask=tm[self.kept_rows_])
        else:
            split = self.split_data(X, y, y_raw)
        X_train, X_test = split["X_train"], split["X_test"]

        # 1. Duplicate feature columns, judged on training data only
        self.dropped_duplicate_cols_ = []
        if self.remove_duplicate_cols:
            for c1, c2 in detect_duplicate_columns(X_train):
                if c2 not in self.dropped_duplicate_cols_:
                    self.dropped_duplicate_cols_.append(c2)
            if self.dropped_duplicate_cols_:
                X_train = X_train.drop(columns=self.dropped_duplicate_cols_)
                X_test = X_test.drop(columns=self.dropped_duplicate_cols_)

        # 2. Imputation statistics, fitted on training data only
        test_rows_with_missing = int(X_test.isna().any(axis=1).sum())
        self.imputation_values_ = {}
        if self.missing_strategy != "drop_rows":
            for col in X_train.columns:
                if self.missing_strategy == "mean":
                    val = float(X_train[col].mean())
                elif self.missing_strategy == "zero":
                    val = 0.0
                else:
                    val = float(X_train[col].median())
                if np.isnan(val):
                    val = 0.0
                self.imputation_values_[col] = val
            X_train = X_train.fillna(self.imputation_values_)
            X_test = X_test.fillna(self.imputation_values_)

        self.feature_names_ = list(X_train.columns)
        split.update({
            "X_train": X_train,
            "X_test": X_test,
            "n_features": len(self.feature_names_),
            "feature_names": self.feature_names_,
        })
        summary.update({
            "final_features": len(self.feature_names_),
            "duplicate_columns_removed": list(self.dropped_duplicate_cols_),
            "fitted_on": "training partition only",
            "test_rows_with_missing_before_imputation": test_rows_with_missing,
        })
        self.preprocessing_summary_ = summary
        return split, summary
