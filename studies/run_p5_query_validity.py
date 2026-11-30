"""
Proposal P5: valid inputs x valid explainer queries.

2 x 2 design per model-agnostic explainer (LIME, KernelSHAP), single XGBoost detector:
    inputs   single-feature vs dependency-consistent (coupled) perturbation of test flows
    queries  standard (the explainer queries the model on whatever points it generates)
             vs repaired (every query is projected onto CICFlowMeter-consistent flows by
             studies.query_repair.project_valid before the model sees it; after El-Mahmoud et al., 2026)
Per variant: explanation similarity original vs perturbed (same random seed for both, i.e. common
random numbers), noise floor (same input, new seed), agreement with exact TreeSHAP of the same flow,
and the share of the explainer's own queries that break the dependency rules.

    python -m studies.run_p5_query_validity --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed 42 \
        --out reports/studies/p5_query_validity/tuesday/seed_42
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_model_instability import _Names, generate_candidates  # noqa: E402
from src.batch_experiment import select_records  # noqa: E402
from src.experiment_data import SPLIT_RANDOM, SPLIT_TEMPORAL, prepare_split  # noqa: E402
from src.gap_analysis import cluster_mean_ci  # noqa: E402
from src.model_instability import build_family  # noqa: E402
from src.network_constraints import STATUS_FAIL, evaluate_rules  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.robustness_metrics import compare_explanations  # noqa: E402
from studies.guard import guarded_out  # noqa: E402
from studies.query_repair import project_valid  # noqa: E402

FEATURES = ("Flow Duration", "Total Length of Fwd Packets", "Flow Bytes/s", "Total Fwd Packets")
VARIANTS = ("lime_standard", "lime_repaired", "kshap_standard", "kshap_repaired")


class QueryLog:
    """Wraps the model's margin for an explainer; optionally repairs queries; counts rule-breaking queries."""

    def __init__(self, model, names, repaired: bool, audit_every: int = 1):
        self.model, self.names, self.repaired = model, list(names), repaired
        self.n = self.bad = 0
        self.audit_every, self._calls = audit_every, 0

    def margin(self, A) -> np.ndarray:
        Z = pd.DataFrame(np.asarray(A, dtype=float), columns=self.names)
        if self.repaired:
            Z = project_valid(Z)
        self._calls += 1
        if self._calls % self.audit_every == 0:
            k = min(len(Z), 500)
            self.n += k
            self.bad += int((evaluate_rules(Z.iloc[:k]) == STATUS_FAIL).any(axis=1).sum())
        return np.asarray(self.model.score(Z), dtype=float)

    def proba(self, A) -> np.ndarray:
        p = 1 / (1 + np.exp(-self.margin(A)))
        return np.c_[1 - p, p]


def make_explainers(model, X_bg: pd.DataFrame, names, lime_samples, kshap_samples):
    from lime.lime_tabular import LimeTabularExplainer
    out = {}
    bg = shap.kmeans(X_bg[names].to_numpy(dtype=float), 10)
    for repaired in (False, True):
        tag = "repaired" if repaired else "standard"
        ql = QueryLog(model, names, repaired)
        out[f"lime_{tag}"] = (ql, lambda x, seed, ql=ql: _lime(ql, X_bg, names, x, seed, lime_samples))
        qk = QueryLog(model, names, repaired)
        ke = shap.KernelExplainer(qk.margin, bg)
        out[f"kshap_{tag}"] = (qk, lambda x, seed, ke=ke: _kshap(ke, x, seed, kshap_samples))
    return out


def _lime(ql, X_bg, names, x, seed, n):
    from lime.lime_tabular import LimeTabularExplainer
    ex = LimeTabularExplainer(X_bg[names].to_numpy(dtype=float), feature_names=names, class_names=["b", "a"],
                              mode="classification", discretize_continuous=True, random_state=seed)
    e = ex.explain_instance(np.asarray(x, dtype=float), ql.proba, num_features=len(names), num_samples=n, labels=(1,))
    w = np.zeros(len(names))
    for i, v in e.as_map()[1]:
        w[i] = v
    return w


def _kshap(ke, x, seed, n):
    np.random.seed(seed)
    return np.asarray(ke.shap_values(np.asarray(x, dtype=float)[None, :], nsamples=n, silent=True), dtype=float).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--attack-cap", type=int, default=None)
    ap.add_argument("--records-per-class", type=int, default=10)
    ap.add_argument("--lime-samples", type=int, default=2000)
    ap.add_argument("--kshap-samples", type=int, default=400)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = guarded_out(args.out, "p5_query_validity")
    t0 = time.time()

    split, _, sampling = prepare_split(args.csv, random_seed=args.seed, split=args.split,
                                       gap_fraction=args.gap, attack_cap=args.attack_cap)
    X_tr, y_tr, X_test = split["X_train"], split["y_train"], split["X_test"]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=args.seed)
    names = list(X_tr.columns)
    model = build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed)
    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    chosen = select_records(split["y_raw_test"], args.records_per_class, args.seed, model.predict(X_test) == y_true)
    exp = PerturbationExperiment(_Names(names), None, X_fit)
    P, M = generate_candidates(exp, X_test, chosen, FEATURES, 1, args.seed)
    X0 = X_test.iloc[chosen["record_pos"].to_numpy()][names].astype(float).reset_index(drop=True)
    pos = {p: i for i, p in enumerate(chosen["record_pos"])}
    ri = M["record_pos"].map(pos).to_numpy()
    y0 = model.predict(X0)
    M["label_kept"] = model.predict(P) == y0[ri]
    P, M = P[M["label_kept"].to_numpy()].reset_index(drop=True), M[M["label_kept"]].reset_index(drop=True)
    ri = M["record_pos"].map(pos).to_numpy()
    tree0, treeP = model.shap(X0), model.shap(P)
    bg = X_fit.sample(min(2000, len(X_fit)), random_state=args.seed)
    explainers = make_explainers(model, bg, names, args.lime_samples, args.kshap_samples)
    _log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)  # noqa: E731
    _log(f"{len(chosen)} records, {len(P)} label-kept perturbed flows")

    rows, floor, agree, qstats = [], [], [], {}
    ck = out / "checkpoints"
    ck.mkdir(exist_ok=True)
    for v, (ql, explain) in explainers.items():
        if (ck / f"{v}.json").exists():                # finished in an earlier (interrupted) run
            rows += pd.read_parquet(ck / f"{v}_pairs.parquet").to_dict("records")
            floor += pd.read_parquet(ck / f"{v}_floor.parquet").to_dict("records")
            agree += pd.read_parquet(ck / f"{v}_agree.parquet").to_dict("records")
            qstats[v] = json.loads((ck / f"{v}.json").read_text())
            continue
        n_rows, n_floor, n_agree = len(rows), len(floor), len(agree)
        sA, sB = args.seed * 13 + 1, args.seed * 13 + 2
        e0 = {i: explain(X0.iloc[i].to_numpy(), sA) for i in range(len(X0))}
        for i in range(len(X0)):
            eb = explain(X0.iloc[i].to_numpy(), sB)
            c = compare_explanations(e0[i], eb)
            floor.append({"variant": v, "record_pos": int(chosen.record_pos.iloc[i]), "ers": c["ers"],
                          "top5_overlap": c["top5_overlap"], "cosine": c["cosine"]})
            t = compare_explanations(tree0[i], e0[i])
            agree.append({"variant": v, "record_pos": int(chosen.record_pos.iloc[i]),
                          "cosine_vs_treeshap": t["cosine"], "top5_vs_treeshap": t["top5_overlap"]})
        for j in range(len(P)):
            ep = explain(P.iloc[j].to_numpy(), sA)
            c = compare_explanations(e0[ri[j]], ep)
            rows.append({"variant": v, "record_pos": int(M.record_pos[j]), "feature": M.feature[j], "mode": M["mode"][j],
                         "ers": c["ers"], "top5_overlap": c["top5_overlap"], "cosine": c["cosine"],
                         "treeshap_ers": compare_explanations(tree0[ri[j]], treeP[j])["ers"]})
        qstats[v] = {"queries_audited": ql.n, "rule_breaking_share": ql.bad / ql.n if ql.n else None}
        pd.DataFrame(rows[n_rows:]).to_parquet(ck / f"{v}_pairs.parquet", index=False)
        pd.DataFrame(floor[n_floor:]).to_parquet(ck / f"{v}_floor.parquet", index=False)
        pd.DataFrame(agree[n_agree:]).to_parquet(ck / f"{v}_agree.parquet", index=False)
        (ck / f"{v}.json").write_text(json.dumps(qstats[v]), encoding="utf-8")
        _log(f"{v} done; rule-breaking query share {qstats[v]['rule_breaking_share']}")

    R, FL, AG = pd.DataFrame(rows), pd.DataFrame(floor), pd.DataFrame(agree)
    R.to_parquet(out / "pairs.parquet", index=False)
    FL.to_parquet(out / "noise_floor.parquet", index=False)
    AG.to_parquet(out / "treeshap_agreement.parquet", index=False)
    summ = []
    for v in VARIANTS:
        for m in ("ers", "top5_overlap"):
            for mode in ("single", "coupled"):
                g = R[(R.variant == v) & (R["mode"] == mode)]
                summ.append({"variant": v, "quantity": f"level {mode}", "metric": m,
                             **cluster_mean_ci(g[m], g["record_pos"], args.n_boot, args.seed)})
            w = R[R.variant == v].pivot_table(index=["record_pos", "feature"], columns="mode", values=m).dropna()
            d = (w["coupled"] - w["single"]).reset_index()
            summ.append({"variant": v, "quantity": "coupled - single", "metric": m,
                         **cluster_mean_ci(d[0], d["record_pos"], args.n_boot, args.seed)})
            g = FL[FL.variant == v]
            summ.append({"variant": v, "quantity": "noise floor", "metric": m,
                         **cluster_mean_ci(g[m], g["record_pos"], args.n_boot, args.seed)})
        g = AG[AG.variant == v]
        summ.append({"variant": v, "quantity": "agreement with TreeSHAP", "metric": "cosine",
                     **cluster_mean_ci(g["cosine_vs_treeshap"], g["record_pos"], args.n_boot, args.seed)})
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    meta = {"source_csv": args.csv, "seed": args.seed, "split": args.split, "sampling": sampling,
            "n_records": int(len(chosen)), "n_pairs": int(len(P)), "query_validity": qstats,
            "lime_samples": args.lime_samples, "kshap_samples": args.kshap_samples, "features": FEATURES,
            "runtime_seconds": round(time.time() - t0, 1)}
    (out / "study_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(f"done -> {out}")


if __name__ == "__main__":
    main()
