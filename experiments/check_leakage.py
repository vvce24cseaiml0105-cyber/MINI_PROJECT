"""
Near-duplicate leakage check (research plan quality gate).

Exact duplicates are removed before the split, but brute-force attack flows can be nearly
identical. For each test record this measures the distance (robust-scaled features) to its
nearest training record, and reports a 1-nearest-neighbour accuracy as a memorisation baseline.

Usage: python -m experiments.check_leakage [path to CSV] [--split random|temporal] [--gap 0.05] [--seed 42]
"""
import argparse, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from src.experiment_data import prepare_split
from src.model_training import IDSModelTrainer

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="D:/Tuesday-WorkingHours.pcap_ISCX.csv")
ap.add_argument("--split", default="random", choices=["random", "temporal"])
ap.add_argument("--gap", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
split, _, meta = prepare_split(args.csv, random_seed=args.seed, split=args.split, gap_fraction=args.gap)
print(f"split={args.split} gap={args.gap} | train {split['n_train']} test {split['n_test']}")
Xtr, Xte = split["X_train"].astype(float), split["X_test"].astype(float)
ytr, yte, yraw = split["y_train"].to_numpy(), split["y_test"].to_numpy(), split["y_raw_test"].to_numpy()

sc = RobustScaler(quantile_range=(5, 95)).fit(Xtr)
A, Bm = np.nan_to_num(sc.transform(Xtr)), np.nan_to_num(sc.transform(Xte))
nn = NearestNeighbors(n_neighbors=1).fit(A)
d, idx = nn.kneighbors(Bm)
d = d[:, 0]
same_label = ytr[idx[:, 0]] == yte
# reference scale: typical NN distance between training records of the same class
d_tr, _ = NearestNeighbors(n_neighbors=2).fit(A).kneighbors(A[:3000])
print("median train->train NN distance:", round(float(np.median(d_tr[:, 1])), 4))
for cls in ["BENIGN", "FTP-Patator", "SSH-Patator"]:
    m = yraw == cls
    print(f"{cls:12s} n={m.sum():5d} | NN dist median {np.median(d[m]):.4f} | <0.01: {(d[m] < 0.01).mean():.1%}"
          f" | <0.05: {(d[m] < 0.05).mean():.1%} | NN same label: {same_label[m].mean():.2%}")

# 1-NN classifier accuracy as a memorisation baseline
print("1-NN accuracy:", f"{same_label.mean():.4%}")
# How does XGBoost do on test records far from any training record?
tr = IDSModelTrainer(); tr.train(split["X_train"], split["y_train"])
pred = tr.predict(split["X_test"])
far = d > np.quantile(d, 0.9)
print(f"XGB accuracy overall {np.mean(pred == yte):.4%} | on farthest 10% of test records {np.mean(pred[far] == yte[far]):.4%} (n={far.sum()})")
