"""
Proposal P7: robustness of narrative explanations of flow alerts.

For a sample of correctly classified test flows and their label-preserving single and coupled
perturbations, each narrator writes an explanation of the original and of the perturbed flow.
Scores: features cited vs the SHAP top-k (faithfulness) and cited-feature agreement between the
original and the perturbed narrative (stability), next to SHAP's own top-k stability.

The template narrator always runs. The Claude narrator runs only with --run-llm, and stops after
--max-calls requests (API calls cost money; the call count is printed before any request is sent).

    python -m studies.run_p7_llm --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed 42 \
        --out reports/studies/p7_llm/tuesday/seed_42 [--run-llm --max-calls 120]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.run_model_instability import _Names, generate_candidates  # noqa: E402
from src.batch_experiment import select_records  # noqa: E402
from src.experiment_data import SPLIT_RANDOM, SPLIT_TEMPORAL, prepare_split  # noqa: E402
from src.model_instability import build_family  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.robustness_metrics import compare_explanations  # noqa: E402
from studies.guard import guarded_out  # noqa: E402
from studies.llm_explanations import (ClaudeNarrator, TemplateNarrator, cited_features, faithfulness,  # noqa: E402
                                      stability)

FEATURES = ("Flow Duration", "Total Length of Fwd Packets", "Flow Bytes/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--attack-cap", type=int, default=None)
    ap.add_argument("--records-per-class", type=int, default=5)
    ap.add_argument("--run-llm", action="store_true")
    ap.add_argument("--max-calls", type=int, default=120)
    ap.add_argument("--local-llm", default=None, metavar="HF_MODEL_ID",
                    help="also run a free local open-weight model, e.g. Qwen/Qwen2.5-1.5B-Instruct (no API, no cost)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = guarded_out(args.out, "p7_llm")
    t0 = time.time()

    split, _, _ = prepare_split(args.csv, random_seed=args.seed, split=args.split, gap_fraction=args.gap,
                                attack_cap=args.attack_cap)
    X_tr, y_tr, X_test = split["X_train"], split["y_train"], split["X_test"]
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=args.seed)
    names = list(X_tr.columns)
    model = build_family("xgb", X_fit, y_fit, X_val, y_val, args.seed)
    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    chosen = select_records(split["y_raw_test"], args.records_per_class, args.seed, model.predict(X_test) == y_true)
    P, M = generate_candidates(PerturbationExperiment(_Names(names), None, X_fit), X_test, chosen, FEATURES, 1, args.seed)
    X0 = X_test.iloc[chosen["record_pos"].to_numpy()][names].astype(float).reset_index(drop=True)
    pos = {p: i for i, p in enumerate(chosen["record_pos"])}
    ri = M["record_pos"].map(pos).to_numpy()
    keep = model.predict(P) == model.predict(X0)[ri]
    P, M, ri = P[keep].reset_index(drop=True), M[keep].reset_index(drop=True), ri[keep]
    phi0, phiP = model.shap(X0), model.shap(P)
    m0, mP = model.score(X0), model.score(P)

    narrators = [TemplateNarrator()]
    n_calls = len(X0) + len(P)
    print(f"{len(X0)} flows, {len(P)} label-kept perturbed flows: {n_calls} narratives per narrator", flush=True)
    llm_note = "not run (pass --run-llm to call the API)"
    if args.local_llm:
        from studies.llm_explanations import LocalNarrator
        narrators.append(LocalNarrator(args.local_llm))
        llm_note = f"local model {args.local_llm} (free, on this machine)"
    if args.run_llm:
        if n_calls > args.max_calls:
            raise SystemExit(f"{n_calls} calls needed, above --max-calls {args.max_calls}; lower --records-per-class")
        narrators.append(ClaudeNarrator())
        llm_note = f"run with {ClaudeNarrator.name}"

    rows, texts = [], []
    for nar in narrators:
        dec = lambda m: "attack" if m > 0 else "benign"  # noqa: E731
        t0s = [nar(names, X0.iloc[i].to_numpy(), phi0[i], dec(m0[i]), m0[i]) for i in range(len(X0))]
        c0 = [cited_features(t, names) for t in t0s]
        for i, t in enumerate(t0s):
            texts.append({"narrator": nar.name, "record_pos": int(chosen.record_pos.iloc[i]), "kind": "original", "text": t})
        for j in range(len(P)):
            t = nar(names, P.iloc[j].to_numpy(), phiP[j], dec(mP[j]), mP[j])
            texts.append({"narrator": nar.name, "record_pos": int(M.record_pos[j]), "kind": f"{M['mode'][j]}:{M.feature[j]}", "text": t})
            cp = cited_features(t, names)
            i = ri[j]
            rows.append({"narrator": nar.name, "record_pos": int(M.record_pos[j]), "feature": M.feature[j],
                         "mode": M["mode"][j], **faithfulness(c0[i], names, phi0[i]),
                         **stability(c0[i], cp), "shap_top5_overlap": compare_explanations(phi0[i], phiP[j])["top5_overlap"]})
        print(f"[{time.time() - t0:5.0f}s] {nar.name} done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(texts).to_json(out / "narratives.jsonl", orient="records", lines=True)
    summ = R.groupby(["narrator", "mode"])[["cited_in_shap_topk", "top1_cited_first", "cited_jaccard",
                                             "same_first_feature", "shap_top5_overlap"]].mean(numeric_only=False)
    summ.to_csv(out / "summary.csv")
    meta = {"seed": args.seed, "csv": args.csv, "n_flows": int(len(X0)), "n_pairs": int(len(P)), "llm": llm_note,
            "llm_calls": getattr(narrators[-1], "calls", 0), "llm_refusals": getattr(narrators[-1], "refusals", 0)}
    (out / "study_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
