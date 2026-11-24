"""
Data loading and dataset inspection utilities for CICIDS2017 in XAI-IDS.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np

from src.validation import normalize_column_name, DatasetValidationError


def inspect_raw_csv_metadata(file_path_or_buffer, filename: str = "dataset.csv") -> Dict[str, Any]:
    """
    Inspects CSV file header and initial rows to determine column count,
    initial data types, and estimated size without loading the entire file into memory.
    """
    try:
        # Read a preview chunk
        preview_df = pd.read_csv(file_path_or_buffer, nrows=100)
    except Exception as e:
        raise DatasetValidationError(f"Failed to read CSV '{filename}': {str(e)}")

    normalized_cols = [normalize_column_name(c) for c in preview_df.columns]
    
    return {
        "filename": filename,
        "preview_shape": preview_df.shape,
        "raw_columns": list(preview_df.columns),
        "normalized_columns": normalized_cols,
        "column_count": len(preview_df.columns),
        "preview_dtypes": {c: str(t) for c, t in preview_df.dtypes.items()},
    }


def _compression_for(filename: str) -> Optional[str]:
    name = filename.lower()
    for ext, comp in ((".gz", "gzip"), (".zip", "zip"), (".bz2", "bz2"), (".xz", "xz"), (".zst", "zstd")):
        if name.endswith(ext):
            return comp
    return None


def _shrink(chunk: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to float32 (half of float64's RAM). CICIDS2017 'Infinity'
    strings become inf; text columns such as the Label stay as strings."""
    for col in chunk.columns:
        s = chunk[col]
        if pd.api.types.is_numeric_dtype(s):
            chunk[col] = s.astype(np.float32)
        else:
            num = pd.to_numeric(s, errors="coerce")
            # treat as numeric only if every non-empty value parsed (e.g. 'Infinity' -> inf)
            if num.notna().sum() == s.notna().sum() and s.notna().any():
                chunk[col] = num.astype(np.float32)
    return chunk


def _read_memory_efficient(
    file_source, filename: str, sample_size: Optional[int], random_seed: int, chunksize: int
) -> Tuple[pd.DataFrame, int]:
    """Streams the file in chunks so peak RAM stays bounded. When sample_size is set, keeps a
    uniform random sample while streaming (each row gets a random key; the smallest
    sample_size keys win), so the full file never sits in memory.
    Returns (df, total_rows_in_file)."""
    if filename.lower().endswith(".parquet"):
        df = _shrink(pd.read_parquet(file_source))
        total = len(df)
        if sample_size is not None and sample_size < total:
            df = df.sample(n=sample_size, random_state=random_seed)
        return df.reset_index(drop=True), total

    rng = np.random.default_rng(random_seed)
    kept, kept_keys, total = [], np.empty(0), 0
    reader = pd.read_csv(file_source, chunksize=chunksize, compression=_compression_for(filename),
                         encoding="latin-1", na_values=["NaN", "nan", ""])
    for chunk in reader:
        chunk = _shrink(chunk)
        total += len(chunk)
        if sample_size is None:
            kept.append(chunk)
            continue
        keys = rng.random(len(chunk))
        pool = pd.concat(kept + [chunk], ignore_index=True) if kept else chunk.reset_index(drop=True)
        pool_keys = np.concatenate([kept_keys, keys])
        if len(pool) > sample_size:
            idx = np.argpartition(pool_keys, sample_size)[:sample_size]
            pool, pool_keys = pool.iloc[idx].reset_index(drop=True), pool_keys[idx]
        kept, kept_keys = [pool], pool_keys

    if not kept:
        raise DatasetValidationError(f"'{filename}' contains no data rows.")
    df = kept[0] if len(kept) == 1 else pd.concat(kept, ignore_index=True)
    # Mixed-type chunks can leave a numeric column as object/float64; normalise once at the end.
    return _shrink(df).reset_index(drop=True), total


def load_dataset(
    file_source,
    filename: str = "dataset.csv",
    sample_size: Optional[int] = None,
    random_seed: int = 42,
    chunksize: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads dataset from a path or file-like buffer.
    Supports sampling for memory protection while tracking metadata.
    """
    try:
        if isinstance(file_source, (str, Path)):
            path = Path(file_source)
            file_bytes = path.stat().st_size if path.exists() else 0
        else:
            # File-like object (e.g. Streamlit UploadedFile)
            if hasattr(file_source, "size"):
                file_bytes = file_source.size
            else:
                file_bytes = 0
            # Reset seek position if available
            if hasattr(file_source, "seek"):
                file_source.seek(0)

        df, original_row_count = _read_memory_efficient(
            file_source, filename, sample_size, random_seed, chunksize or 50_000
        )
    except MemoryError:
        raise DatasetValidationError(
            f"Not enough RAM to load '{filename}'. Enable 'Safe Sampling' and lower 'Max Rows to Load'."
        )
    except Exception as e:
        raise DatasetValidationError(f"Could not parse CSV '{filename}': {str(e)}")

    is_sampled = len(df) < original_row_count

    metadata = {
        "filename": filename,
        "file_size_bytes": file_bytes,
        "file_size_mb": round(file_bytes / (1024 * 1024), 2) if file_bytes > 0 else None,
        "total_rows_in_file": original_row_count,
        "loaded_rows": len(df),
        "total_columns": len(df.columns),
        "is_sampled": is_sampled,
        "sample_size": sample_size if is_sampled else None,
        "random_seed": random_seed if is_sampled else None,
    }

    return df, metadata


def compute_dataset_diagnostics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes rigorous dataset diagnostics:
    - Missing values
    - Infinite values (+inf, -inf)
    - Duplicate rows
    - Duplicate feature columns
    - Data types
    """
    # Count duplicate rows
    duplicate_rows_count = int(df.duplicated().sum())

    # Check infinite and missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts = {}
    missing_counts = {}

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            missing_counts[col] = missing_count

    for col in numeric_cols:
        col_inf = int(np.isinf(df[col]).sum())
        if col_inf > 0:
            inf_counts[col] = col_inf

    # Check duplicate columns (identical values across different column names)
    duplicate_feature_pairs = []
    col_names = list(df.columns)
    # Fast check using sample if dataframe is large
    check_df = df.iloc[:1000] if len(df) > 1000 else df
    for i in range(len(col_names)):
        for j in range(i + 1, len(col_names)):
            c1, c2 = col_names[i], col_names[j]
            try:
                if (check_df[c1] == check_df[c2]).all():
                    # Double check on full df if sample matched
                    if (df[c1] == df[c2]).all():
                        duplicate_feature_pairs.append((c1, c2))
            except Exception:
                pass

    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "duplicate_rows": duplicate_rows_count,
        "duplicate_feature_pairs": duplicate_feature_pairs,
        "columns_with_missing": missing_counts,
        "total_missing_values": sum(missing_counts.values()),
        "columns_with_inf": inf_counts,
        "total_inf_values": sum(inf_counts.values()),
        "numeric_column_count": len(numeric_cols),
        "categorical_column_count": len(df.columns) - len(numeric_cols),
    }


def generate_benchmark_cicids2017_dataset(n_samples: int = 1500, random_seed: int = 42) -> pd.DataFrame:
    """
    Generates a SYNTHETIC demo dataset that follows the CICIDS2017 column schema,
    with BENIGN / FTP-Patator / SSH-Patator labels.

    WARNING: values are randomly generated, not captured traffic and not CICIDS2017
    records. Use only for interface/pipeline testing; never report results from it
    as CICIDS2017 results.
    
    This allows immediate end-to-end evaluation and verification of all 12 modules
    without requiring the user to download gigabytes of raw PCAP captures upfront.
    Includes realistic feature names with standard CICIDS2017 column names (with space padding).
    """
    np.random.seed(random_seed)
    
    # Class breakdown: 60% Benign, 20% FTP-Patator, 20% SSH-Patator
    n_benign = int(n_samples * 0.60)
    n_ftp = int(n_samples * 0.20)
    n_ssh = n_samples - n_benign - n_ftp

    labels = (
        ["BENIGN"] * n_benign +
        ["FTP-Patator"] * n_ftp +
        ["SSH-Patator"] * n_ssh
    )

    data: Dict[str, Any] = {}

    # Destination Port: Benign (common 80, 443, 53, ephemeral), FTP (21), SSH (22)
    benign_ports = np.random.choice([80, 443, 53, 8080, 50000], size=n_benign, p=[0.4, 0.4, 0.1, 0.05, 0.05])
    ftp_ports = np.random.choice([21, 2121], size=n_ftp, p=[0.95, 0.05])
    ssh_ports = np.random.choice([22, 2222], size=n_ssh, p=[0.95, 0.05])
    data[" Destination Port"] = np.concatenate([benign_ports, ftp_ports, ssh_ports])

    # Flow Duration (microseconds)
    benign_dur = np.random.exponential(scale=100000, size=n_benign).astype(int) + 50
    ftp_dur = np.random.exponential(scale=20000, size=n_ftp).astype(int) + 10
    ssh_dur = np.random.exponential(scale=40000, size=n_ssh).astype(int) + 20
    data[" Flow Duration"] = np.concatenate([benign_dur, ftp_dur, ssh_dur])

    # Packet counts
    data[" Total Fwd Packets"] = np.concatenate([
        np.random.poisson(lam=8, size=n_benign) + 1,
        np.random.poisson(lam=18, size=n_ftp) + 2,
        np.random.poisson(lam=25, size=n_ssh) + 3,
    ])
    data[" Total Backward Packets"] = np.concatenate([
        np.random.poisson(lam=7, size=n_benign),
        np.random.poisson(lam=12, size=n_ftp),
        np.random.poisson(lam=20, size=n_ssh),
    ])

    # Packet Lengths
    data["Total Length of Fwd Packets"] = data[" Total Fwd Packets"] * np.random.uniform(40, 500, n_samples).astype(int)
    data[" Total Length of Bwd Packets"] = data[" Total Backward Packets"] * np.random.uniform(40, 800, n_samples).astype(int)
    data[" Fwd Packet Length Max"] = np.random.uniform(100, 1460, n_samples)
    data[" Fwd Packet Length Min"] = np.random.uniform(0, 64, n_samples)
    data[" Fwd Packet Length Mean"] = np.random.uniform(40, 400, n_samples)
    data[" Fwd Packet Length Std"] = np.random.uniform(0, 150, n_samples)
    data["Bwd Packet Length Max"] = np.random.uniform(100, 1460, n_samples)
    data[" Bwd Packet Length Min"] = np.random.uniform(0, 64, n_samples)
    data[" Bwd Packet Length Mean"] = np.random.uniform(40, 600, n_samples)
    data[" Bwd Packet Length Std"] = np.random.uniform(0, 200, n_samples)

    # Rates
    dur_sec = np.maximum(data[" Flow Duration"] / 1e6, 0.0001)
    data["Flow Bytes/s"] = (data["Total Length of Fwd Packets"] + data[" Total Length of Bwd Packets"]) / dur_sec
    data[" Flow Packets/s"] = (data[" Total Fwd Packets"] + data[" Total Backward Packets"]) / dur_sec

    # Inter-arrival times
    data[" Flow IAT Mean"] = np.random.exponential(scale=5000, size=n_samples)
    data[" Flow IAT Std"] = np.random.exponential(scale=2000, size=n_samples)
    data[" Flow IAT Max"] = data[" Flow IAT Mean"] * 3
    data[" Flow IAT Min"] = np.random.uniform(0, 100, size=n_samples)
    data["Fwd IAT Total"] = data[" Flow Duration"] * 0.8
    data[" Fwd IAT Mean"] = np.random.exponential(scale=4000, size=n_samples)
    data[" Fwd IAT Std"] = np.random.exponential(scale=1500, size=n_samples)
    data[" Fwd IAT Max"] = data[" Fwd IAT Mean"] * 3
    data[" Fwd IAT Min"] = np.random.uniform(0, 80, size=n_samples)
    data["Bwd IAT Total"] = data[" Flow Duration"] * 0.7
    data[" Bwd IAT Mean"] = np.random.exponential(scale=4000, size=n_samples)
    data[" Bwd IAT Std"] = np.random.exponential(scale=1500, size=n_samples)
    data[" Bwd IAT Max"] = data[" Bwd IAT Mean"] * 3
    data[" Bwd IAT Min"] = np.random.uniform(0, 80, size=n_samples)

    # TCP Flags (Crucial for XAI-IDS perturbation lab!)
    data["Fwd PSH Flags"] = np.concatenate([
        np.random.choice([0, 1], size=n_benign, p=[0.90, 0.10]),
        np.random.choice([0, 1], size=n_ftp, p=[0.20, 0.80]),
        np.random.choice([0, 1], size=n_ssh, p=[0.30, 0.70]),
    ])
    data[" Bwd PSH Flags"] = np.zeros(n_samples, dtype=int)
    data[" Fwd URG Flags"] = np.zeros(n_samples, dtype=int)
    data[" Bwd URG Flags"] = np.zeros(n_samples, dtype=int)
    data["FIN Flag Count"] = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
    data[" SYN Flag Count"] = np.concatenate([
        np.random.choice([0, 1], size=n_benign, p=[0.80, 0.20]),
        np.random.choice([0, 1], size=n_ftp, p=[0.10, 0.90]),
        np.random.choice([0, 1], size=n_ssh, p=[0.15, 0.85]),
    ])
    data[" RST Flag Count"] = np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05])
    data[" PSH Flag Count"] = np.concatenate([
        np.random.choice([0, 1], size=n_benign, p=[0.70, 0.30]),
        np.random.choice([0, 1], size=n_ftp, p=[0.15, 0.85]),
        np.random.choice([0, 1], size=n_ssh, p=[0.25, 0.75]),
    ])
    data[" ACK Flag Count"] = np.random.choice([0, 1], size=n_samples, p=[0.20, 0.80])
    data[" URG Flag Count"] = np.random.choice([0, 1], size=n_samples, p=[0.90, 0.10])
    data[" CWE Flag Count"] = np.zeros(n_samples, dtype=int)
    data[" ECE Flag Count"] = np.zeros(n_samples, dtype=int)

    # Header and packet size characteristics
    data[" Fwd Header Length"] = data[" Total Fwd Packets"] * 20
    data[" Bwd Header Length"] = data[" Total Backward Packets"] * 20
    data["Fwd Packets/s"] = data[" Total Fwd Packets"] / dur_sec
    data[" Bwd Packets/s"] = data[" Total Backward Packets"] / dur_sec
    data[" Min Packet Length"] = np.random.uniform(0, 40, size=n_samples)
    data[" Max Packet Length"] = np.random.uniform(100, 1460, size=n_samples)
    data[" Packet Length Mean"] = np.random.uniform(40, 500, size=n_samples)
    data[" Packet Length Std"] = np.random.uniform(10, 150, size=n_samples)
    data[" Packet Length Variance"] = data[" Packet Length Std"] ** 2
    data[" Down/Up Ratio"] = np.round(data[" Total Backward Packets"] / np.maximum(data[" Total Fwd Packets"], 1), 1)
    data[" Average Packet Size"] = data[" Packet Length Mean"]
    data[" Avg Fwd Segment Size"] = data[" Fwd Packet Length Mean"]
    data[" Avg Bwd Segment Size"] = data[" Bwd Packet Length Mean"]
    data["Subflow Fwd Packets"] = data[" Total Fwd Packets"]
    data[" Subflow Fwd Bytes"] = data["Total Length of Fwd Packets"]
    data[" Subflow Bwd Packets"] = data[" Total Backward Packets"]
    data[" Subflow Bwd Bytes"] = data[" Total Length of Bwd Packets"]
    data["Init_Win_bytes_forward"] = np.random.choice([8192, 29200, 65535, -1], size=n_samples)
    data[" Init_Win_bytes_backward"] = np.random.choice([8192, 29200, 65535, -1], size=n_samples)
    data[" act_data_pkt_fwd"] = np.maximum(0, data[" Total Fwd Packets"] - 1)
    data[" min_seg_size_forward"] = np.random.choice([20, 32], size=n_samples)
    data["Active Mean"] = np.random.exponential(scale=1000, size=n_samples)
    data[" Active Std"] = np.random.exponential(scale=500, size=n_samples)
    data[" Active Max"] = data["Active Mean"] * 2
    data[" Active Min"] = np.random.uniform(0, 50, size=n_samples)
    data["Idle Mean"] = np.random.exponential(scale=5000, size=n_samples)
    data[" Idle Std"] = np.random.exponential(scale=2000, size=n_samples)
    data[" Idle Max"] = data["Idle Mean"] * 2
    data[" Idle Min"] = np.random.uniform(0, 100, size=n_samples)

    # An intentional duplicate feature column (as identified in CICIDS2017 research synopsis)
    data["Fwd Header Length.1"] = data[" Fwd Header Length"]

    # Target Label (with leading/trailing space as is authentic in CICIDS2017)
    data[" Label"] = labels

    df = pd.DataFrame(data)
    return df
