"""
Experiments for the open gaps named by AL-Essa et al. (2026), Discover AI 6:1811, Sect. 5.

Part A (gap 1) - explanation-directed search that keeps the label and the confidence.
    For every selected record, constraint (label only; |dLogOdds| <= 0.5; <= 0.1), mode
    (single = unconstrained, coupled = dependency-consistent) and policy (guided attack,
    random walk with the same query budget). See src/explanation_attack.py.

Part B (gap 3) - other explanation paradigms on prediction-preserving perturbations.
    LIME (local surrogate) with its noise floor, and a greedy counterfactual, next to SHAP, on
    the same (record, feature, candidate) slots in single and coupled mode. See
    src/alt_explainers.py.

Usage:
    python -m experiments.run_gap_extensions --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv \
        --records-per-class 30 --seed 42 --out reports/gaps/tuesday/seed_42

Writes attack_runs.parquet, attack_summary.csv, attack_contrasts.csv,
alt_pairs.parquet, alt_noise.parquet, alt_summary.csv, run_metadata.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment_data import prepare_split, SPLIT_RANDOM, SPLIT_TEMPORAL  # noqa: E402
from src.model_training import IDSModelTrainer  # noqa: E402
from src.explainability import SHAPExplainerManager  # noqa: E402
from src.perturbation import PerturbationExperiment  # noqa: E402
from src.batch_experiment import select_records, DEFAULT_FEATURES  # noqa: E402
from src.coupled_perturbation import coupled_perturb  # noqa: E402
from src.network_constraints import evaluate_rules, STATUS_FAIL  # noqa: E402
from src.robustness_metrics import compare_explanations  # noqa: E402
from src.validation import validate_feature_value_constraint  # noqa: E402
from src.explanation_attack import ExplanationAttack, AttackConfig, CONTROLLABLE_FEATURES  # noqa: E402
from src.alt_explainers import LimeExplainer, GreedyCounterfactual, counterfactual_agreement  # noqa: E402
from src.gap_analysis import summarise_attacks, paired_attack_contrasts, summarise_alt  # noqa: E402

ATTACK_TOLERANCES = (None, 0.5, 0.1)


def _log(t0, msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def part_a(exp, X_test, chosen, args, t0):
    atk = ExplanationAttack(exp)
    rows = []
    for i, rec in enumerate(chosen.itertuples()):
        x0 = X_test.iloc[rec.record_pos]
        for ti, tol in enumerate(ATTACK_TOLERANCES):
            seed = args.seed * 100_000 + rec.record_pos * 10 + ti
            cfg = AttackConfig(n_steps=args.steps, n_proposals=args.proposals, margin_tolerance=tol, seed=seed)
            for mode in ("single", "coupled"):
                for policy in ("guided", "random"):
                    r = atk.run(x0, mode, policy, cfg)
                    rows.append({"record_pos": int(rec.record_pos), "true_class": rec.true_class, **r})
        if (i + 1) % 10 == 0 or i + 1 == len(chosen):
            _log(t0, f"part A {i + 1}/{len(chosen)} records")
    return pd.DataFrame(rows)


def _perturbed(exp, x, feature, value, mode, failed0):
    ok, _ = validate_feature_value_constraint(feature, value, exp.constraints)
    if not ok:
        return None
    if mode == "coupled":
        cp = coupled_perturb(x, feature, value)
        if not cp.feasible:
            return None
        y = cp.record[exp.feature_names].astype(float)
        st = evaluate_rules(pd.DataFrame([y])).iloc[0]
        if any(s == STATUS_FAIL and not failed0.get(rid, False) for rid, s in st.items()):
            return None
        return y
    y = x.copy()
    y[feature] = value
    return y


def part_b(exp, trainer, shap_mgr, X_train, X_test, chosen, args, t0):
    lime = LimeExplainer(trainer, X_train, num_samples=args.lime_samples, seed=args.seed)
    cf = GreedyCounterfactual(trainer, X_train, exp.feature_scale_)
    names = exp.feature_names
    pairs, noise = [], []
    for i, rec in enumerate(chosen.itertuples()):
        x = X_test.iloc[rec.record_pos][names].astype(float)
        y0 = int(trainer.predict(pd.DataFrame([x]))[0])
        failed0 = (evaluate_rules(pd.DataFrame([x])).iloc[0] == STATUS_FAIL)
        phi0 = shap_mgr.extract_shap_matrix(pd.DataFrame([x]))[0]
        s_a, s_b = args.seed * 7 + rec.record_pos * 3, args.seed * 7 + rec.record_pos * 3 + 1
        lime0 = lime.explain(x, seed=s_a)
        lime0b = lime.explain(x, seed=s_b)
        nf = compare_explanations(lime0, lime0b)
        noise.append({"record_pos": int(rec.record_pos), "true_class": rec.true_class,
                      "lime_ers": nf["ers"], "lime_cosine": nf["cosine"], "lime_top5": nf["top5_overlap"]})
        cf0 = cf.explain(x)
        rng = np.random.RandomState(args.seed + rec.record_pos)
        feats = rng.choice(list(DEFAULT_FEATURES), size=args.slots, replace=len(DEFAULT_FEATURES) < args.slots)
        for slot, f in enumerate(feats):
            value = exp.generate_candidate_values(f, float(x[f]), n_candidates=1,
                                                  random_seed=args.seed + 1000 * rec.record_pos + slot)[0]
            for mode in ("single", "coupled"):
                xp = _perturbed(exp, x, f, value, mode, failed0)
                if xp is None:
                    continue
                if int(trainer.predict(pd.DataFrame([xp]))[0]) != y0:
                    continue
                phi = shap_mgr.extract_shap_matrix(pd.DataFrame([xp]))[0]
                sh = compare_explanations(phi0, phi)
                lm = compare_explanations(lime0, lime.explain(xp, seed=s_b))        # independent seeds
                lc = compare_explanations(lime0, lime.explain(xp, seed=s_a))        # common random numbers
                cfp = cf.explain(xp)
                ag = counterfactual_agreement(cf0, cfp)
                tr = cf.transfer_flips(cf0, xp)
                pairs.append({
                    "record_pos": int(rec.record_pos), "true_class": rec.true_class, "slot": slot,
                    "feature": f, "mode": mode,
                    "input_change_norm": float(((xp - x).abs() / exp.feature_scale_.reindex(names)).sum()),
                    "shap_ers": sh["ers"], "shap_cosine": sh["cosine"], "shap_top5": sh["top5_overlap"],
                    "lime_ers": lm["ers"], "lime_cosine": lm["cosine"], "lime_top5": lm["top5_overlap"],
                    "lime_crn_ers": lc["ers"], "lime_crn_cosine": lc["cosine"], "lime_crn_top5": lc["top5_overlap"],
                    "cf_found_original": cf0["found"], "cf_found_perturbed": cfp["found"],
                    "cf_size_original": len(cf0["features"]), "cf_size_perturbed": len(cfp["features"]),
                    "cf_jaccard": ag["cf_jaccard"], "cf_same_first": ag["cf_same_first"],
                    "cf_transfer_valid": tr,
                })
        if (i + 1) % 10 == 0 or i + 1 == len(chosen):
            _log(t0, f"part B {i + 1}/{len(chosen)} records")
    pairs = pd.DataFrame(pairs)
    for c in ("cf_jaccard", "cf_same_first", "cf_transfer_valid"):
        if c in pairs:
            pairs[c] = pd.to_numeric(pairs[c].map(lambda v: np.nan if v is None else float(v)))
    return pairs, pd.DataFrame(noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--records-per-class", type=int, default=30)
    ap.add_argument("--benign-ratio", type=float, default=1.0)
    ap.add_argument("--attack-cap", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=[SPLIT_RANDOM, SPLIT_TEMPORAL], default=SPLIT_RANDOM)
    ap.add_argument("--gap", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--proposals", type=int, default=16)
    ap.add_argument("--slots", type=int, default=6, help="part B: (feature, candidate) slots per record")
    ap.add_argument("--lime-samples", type=int, default=5000)
    ap.add_argument("--parts", default="A,B")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="reports/gaps/run")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split, prep, sampling = prepare_split(args.csv, random_seed=args.seed, split=args.split,
                                          benign_ratio=args.benign_ratio, gap_fraction=args.gap,
                                          attack_cap=args.attack_cap)
    trainer = IDSModelTrainer()
    trainer.train(split["X_train"], split["y_train"])
    X_test = split["X_test"]
    accuracy = float((trainer.predict(X_test) == split["y_test"].to_numpy()).mean())
    shap_mgr = SHAPExplainerManager(trainer.model, trainer.feature_names_)
    exp = PerturbationExperiment(trainer, shap_mgr, split["X_train"])
    y_true = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
    mask = np.asarray(trainer.predict(X_test)).astype(int) == y_true
    chosen = select_records(split["y_raw_test"], args.records_per_class, args.seed, mask)
    _log(t0, f"model trained (accuracy {accuracy:.4%}); {len(chosen)} records")

    parts = {p.strip().upper() for p in args.parts.split(",")}
    meta = {"source_csv": str(args.csv), "sampling": sampling,
            "split": {"method": args.split, "n_train": split["n_train"], "n_test": split["n_test"],
                      "random_seed": args.seed},
            "model": {"held_out_accuracy": accuracy, "n_features": len(trainer.feature_names_)},
            "n_records": int(len(chosen)), "records_per_class": chosen["true_class"].value_counts().to_dict(),
            "parts": sorted(parts)}
    if "A" in parts:
        runs = part_a(exp, X_test, chosen, args, t0)
        runs.to_parquet(out / "attack_runs.parquet", index=False)
        summarise_attacks(runs, args.n_boot, args.seed).to_csv(out / "attack_summary.csv", index=False)
        paired_attack_contrasts(runs, args.n_boot, args.seed).to_csv(out / "attack_contrasts.csv", index=False)
        meta["attack"] = {**AttackConfig().to_dict(), "n_steps": args.steps, "n_proposals": args.proposals,
                          "tolerances": [t for t in ATTACK_TOLERANCES], "controllable_features": list(CONTROLLABLE_FEATURES),
                          "query_budget_per_run": args.steps * args.proposals}
    if "B" in parts:
        pairs, noise = part_b(exp, trainer, shap_mgr, split["X_train"], X_test, chosen, args, t0)
        pairs.to_parquet(out / "alt_pairs.parquet", index=False)
        noise.to_parquet(out / "alt_noise.parquet", index=False)
        summarise_alt(pairs, noise, args.n_boot, args.seed).to_csv(out / "alt_summary.csv", index=False)
        meta["alt"] = {"slots_per_record": args.slots, "lime_num_samples": args.lime_samples,
                       "slot_features": list(DEFAULT_FEATURES), "n_pairs": int(len(pairs)),
                       "counterfactual": "greedy copy from nearest other-class training flow, max 10 features, 3 neighbours"}
    meta["runtime_seconds"] = round(time.time() - t0, 1)
    meta["notes"] = [
        "Only correctly classified test records are used.",
        "Intervals: 95% percentile cluster bootstrap over records.",
        "Attack: black-box greedy random search; guided and random policies share the query budget.",
        "lime_*: original and perturbed explained with different seeds, so they include LIME's own noise "
        "(compare with the noise-floor row); lime_crn_*: same seed for both (common random numbers).",
    ]
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _log(t0, f"done -> {out}")


if __name__ == "__main__":
    main()
