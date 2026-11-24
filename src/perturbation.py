"""
Constrained feature perturbation engine, domain validation,
and prediction preservation testing for XAI-IDS.
"""

from typing import List, Dict, Any, Optional, Tuple, Union, Sequence
import numpy as np
import pandas as pd

from src.config import FEATURE_CONSTRAINTS, SYNOPSIS_KEY_FEATURES, CONFIDENCE_TOLERANCES, MARGIN_TOLERANCES
from src.validation import validate_feature_value_constraint, normalize_column_name, PerturbationError, safe_rate
from src.ers import compute_ers
from src.robustness_metrics import compare_explanations
from src.confidence_validator import (
    evaluate_confidence, empty_confidence_fields, build_confidence_profile,
    tolerance_key, margin_tolerance_key, validate_tolerances, validate_margin_tolerances,
    SCALE_PROBABILITY, SCALE_MARGIN,
)
from src.coupled_perturbation import coupled_perturb
from src.network_constraints import (
    evaluate_rules, validate_perturbation, feature_group, STATUS_FAIL, STATUS_NA,
    DependencyCheck,
)

DEPENDENCY_BASIC = "basic"
DEPENDENCY_ENHANCED = "enhanced"

# How a candidate value is applied to the flow
MODE_SINGLE = "single"     # change only the target feature
MODE_COUPLED = "coupled"   # change the target and adjust dependent features (coupled_perturbation)



class PerturbationExperiment:
    """
    Executes controlled feature perturbations on a baseline network flow instance,
    validates domain plausibility constraints, runs the fixed XGBoost classifier,
    verifies prediction preservation, and computes SHAP explanations and ERS.
    """

    def __init__(
        self,
        model_trainer,
        shap_manager,
        training_df: pd.DataFrame,
        feature_constraints: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.model_trainer = model_trainer
        self.shap_manager = shap_manager
        self.training_df = training_df
        self.constraints = feature_constraints or FEATURE_CONSTRAINTS
        self.feature_names = list(model_trainer.feature_names_)
        # Per-feature training std, used to express input-change size in comparable units
        scale = training_df.reindex(columns=self.feature_names).std(ddof=0)
        self.feature_scale_ = scale.where((scale > 0) & np.isfinite(scale), 1.0).fillna(1.0)

    def generate_candidate_values(
        self,
        feature_name: str,
        original_value: float,
        strategy: str = "observed_training",  # "observed_training", "bounded_numeric", "subset_observed"
        n_candidates: int = 20,
        random_seed: int = 42,
        custom_bounds: Optional[Tuple[float, float]] = None,
        subset_mask: Optional[pd.Series] = None,
    ) -> List[float]:
        """
        Generates candidate perturbed values for the specified feature according to strategy.
        Prioritizes realistic observed domain values.
        """
        np.random.seed(random_seed)
        clean_name = feature_name

        if clean_name not in self.training_df.columns:
            raise PerturbationError(f"Feature '{feature_name}' not found in training dataset.")

        series = self.training_df[clean_name].dropna()
        if subset_mask is not None:
            series = series.loc[subset_mask].dropna()

        # Check domain constraint rules
        key = normalize_column_name(clean_name).lower().replace(" ", "_")
        rule = None
        for rk, r in self.constraints.items():
            if rk == key or rk in key or key in rk:
                rule = r
                break

        is_binary = rule and rule.get("type") == "binary"
        is_integer = rule and rule.get("type") == "integer"

        candidates: List[float] = []

        if strategy == "observed_training" or strategy == "subset_observed":
            # Sample unique observed values from empirical distribution
            unique_vals = series.unique()
            # Exclude exact original value to ensure an actual perturbation
            other_vals = [v for v in unique_vals if v != original_value]
            if len(other_vals) == 0:
                other_vals = list(unique_vals)
            
            sampled = np.random.choice(
                other_vals, 
                size=min(n_candidates, len(other_vals)), 
                replace=(len(other_vals) < n_candidates)
            )
            candidates = [float(v) for v in sampled]

        elif strategy == "bounded_numeric":
            # Continuous / bounded perturbation around original value
            min_bound = custom_bounds[0] if custom_bounds else float(series.min())
            max_bound = custom_bounds[1] if custom_bounds else float(series.max())
            std_dev = float(series.std()) if series.std() > 0 else 1.0

            # Generate delta steps
            steps = np.random.normal(loc=0.0, scale=0.5 * std_dev, size=n_candidates)
            for step in steps:
                val = original_value + step
                val = max(min_bound, min(max_bound, val))
                if is_integer or is_binary:
                    val = round(val)
                if is_binary:
                    val = 1.0 if val >= 0.5 else 0.0
                candidates.append(float(val))

        else:
            raise PerturbationError(f"Unsupported perturbation strategy '{strategy}'.")

        return candidates

    def run_single_feature_experiment(
        self,
        baseline_record: pd.Series,
        feature_name: str,
        strategy: str = "observed_training",
        n_candidates: int = 25,
        random_seed: int = 42,
        custom_bounds: Optional[Tuple[float, float]] = None,
        subset_mask: Optional[pd.Series] = None,
        only_preserve_predictions: bool = True,
        confidence_tolerance: Optional[float] = None,
        confidence_tolerances: Sequence[float] = CONFIDENCE_TOLERANCES,
        confidence_scale: str = SCALE_PROBABILITY,
        margin_tolerances: Sequence[float] = MARGIN_TOLERANCES,
        dependency_level: str = DEPENDENCY_BASIC,
        perturbation_mode: str = MODE_SINGLE,
    ) -> Dict[str, Any]:
        """
        Conducts perturbation experiment for a single record and single target feature.
        1. Explains original baseline record.
        2. Generates candidate perturbations.
        3. Validates domain constraints:
             basic    - per-feature domain check on the perturbed feature (src/validation.py)
             enhanced - basic, plus cross-feature CICFlowMeter dependency rules on the whole
                        perturbed flow (src/network_constraints.py, differential: only rule
                        failures the perturbation introduced count)
           The dependency check is run and logged for every basic-valid candidate at both
           levels; `dependency_level` only decides whether it gates `is_valid`.
        4. Evaluates model prediction on perturbed record.
        5. Computes SHAP explanation for candidate.
        6. Computes ERS.
        7. Records label and confidence preservation at every tolerance in
           `confidence_tolerances` (same candidate pool for each, see confidence_validator).

        Steps 4-7 run for every basic-valid candidate, including ones rejected by the
        enhanced dependency check, so basic vs enhanced can be compared on identical
        candidates from a single run.

        Qualifying candidates for the headline ERS statistics:
            confidence_tolerance set      -> valid, label kept, confidence change <= tolerance
                                             on `confidence_scale` ("probability" or "log-odds")
            only_preserve_predictions     -> valid, label kept
            otherwise                     -> valid
        """
        if perturbation_mode not in (MODE_SINGLE, MODE_COUPLED):
            raise PerturbationError(f"Unknown perturbation_mode '{perturbation_mode}'.")
        if dependency_level not in (DEPENDENCY_BASIC, DEPENDENCY_ENHANCED):
            raise PerturbationError(f"Unknown dependency_level '{dependency_level}'.")
        if confidence_scale not in (SCALE_PROBABILITY, SCALE_MARGIN):
            raise PerturbationError(f"Unknown confidence_scale '{confidence_scale}'.")
        tolerances = list(confidence_tolerances)
        m_tolerances = list(margin_tolerances)
        if confidence_tolerance is not None:
            (tolerances if confidence_scale == SCALE_PROBABILITY else m_tolerances).append(confidence_tolerance)
        tolerances = validate_tolerances(tolerances)
        m_tolerances = validate_margin_tolerances(m_tolerances)

        # Baseline original prediction
        baseline_df = pd.DataFrame([baseline_record])[self.feature_names]
        orig_pred = int(self.model_trainer.predict(baseline_df)[0])
        orig_proba = self.model_trainer.predict_proba(baseline_df)[0]
        orig_margin = float(self.model_trainer.predict_margin(baseline_df)[0])
        orig_val = float(baseline_record[feature_name])

        # Baseline SHAP explanation and dependency-rule status (computed once per record)
        orig_shap_vec = self.shap_manager.extract_shap_vector_for_sample(baseline_record)
        orig_rule_status = evaluate_rules(baseline_df).iloc[0]
        baseline_violations = [rid for rid, s in orig_rule_status.items() if s == STATUS_FAIL]

        # Generate candidates
        candidate_values = self.generate_candidate_values(
            feature_name=feature_name,
            original_value=orig_val,
            strategy=strategy,
            n_candidates=n_candidates,
            random_seed=random_seed,
            custom_bounds=custom_bounds,
            subset_mask=subset_mask,
        )

        group = feature_group(feature_name)
        common_base = {
            "feature_name": feature_name,
            "feature_group": group,
            "original_value": orig_val,
            "original_pred": orig_pred,
            "original_proba_attack": float(orig_proba[1]),
            "original_margin": orig_margin,
        }

        # Pass 1: basic check and construction of every perturbed flow
        slots: List[Optional[Dict[str, Any]]] = []          # finished records (basic-invalid)
        pending: List[Tuple[int, Dict[str, Any], pd.Series]] = []   # (slot index, fields, flow)
        for c_val in candidate_values:
            common = {**common_base, "perturbed_value": c_val}
            basic_valid, basic_reason = validate_feature_value_constraint(
                feature_name=feature_name,
                value=c_val,
                constraints_dict=self.constraints,
            )
            if not basic_valid:
                slots.append({
                    **common,
                    "is_valid": False,
                    "basic_valid": False,
                    "dependency_valid": None,
                    "dependency_introduced": None,
                    "realized_value": None,
                    "coupled_feasible": None,
                    "coupled_changes": None,
                    "n_coupled_changes": None,
                    "input_change_norm": None,
                    "invalid_reason": basic_reason,
                    "perturbed_pred": None,
                    "perturbed_proba_attack": None,
                    "perturbed_margin": None,
                    "prediction_preserved": False,
                    **empty_confidence_fields(tolerances, m_tolerances),
                    "ers": None,
                    "l1_distance": None,
                    "magnitude": None,
                    "cosine": None,
                    "top5_overlap": None,
                    "top5_tie": None,
                })
                continue

            if perturbation_mode == MODE_COUPLED:
                cp = coupled_perturb(baseline_record, feature_name, c_val)
                perturbed_record = cp.record
                fields = {
                    "realized_value": cp.realized_value,
                    "coupled_feasible": cp.feasible,
                    "coupled_changes": ",".join(cp.changed_features),
                    "n_coupled_changes": len(cp.changed_features),
                    "coupled_note": cp.note,
                }
            else:
                perturbed_record = baseline_record.copy()
                perturbed_record[feature_name] = c_val
                fields = {"realized_value": float(c_val), "coupled_feasible": None,
                          "coupled_changes": "", "n_coupled_changes": 0}
            slots.append(None)
            pending.append((len(slots) - 1, {**common, **fields}, perturbed_record))

        # Pass 2: one batched call each for rules, model and SHAP over all basic-valid flows
        if pending:
            P = pd.DataFrame([p[2] for p in pending]).reset_index(drop=True)[self.feature_names]
            base_row = baseline_df.iloc[0].astype(float)
            change_norm = ((P.astype(float) - base_row).abs() / self.feature_scale_).sum(axis=1).to_numpy()

            status = evaluate_rules(P)
            orig_failed = (orig_rule_status == STATUS_FAIL).reindex(status.columns).to_numpy()
            introduced_mask = (status.to_numpy() == STATUS_FAIL) & ~orig_failed
            na_mask = status.to_numpy() == STATUS_NA
            rule_ids = list(status.columns)

            preds = np.asarray(self.model_trainer.predict(P)).astype(int)
            probas = np.asarray(self.model_trainer.predict_proba(P))[:, 1]
            margins = self.model_trainer.predict_margin(P)
            shap_mat = self.shap_manager.extract_shap_matrix(P)

            for j, (slot, fields, _) in enumerate(pending):
                dep = DependencyCheck(
                    valid=not introduced_mask[j].any(),
                    introduced=[rule_ids[k] for k in np.flatnonzero(introduced_mask[j])],
                    pre_existing=list(baseline_violations),
                    not_checked=[rule_ids[k] for k in np.flatnonzero(na_mask[j])],
                )
                is_valid = dep.valid if dependency_level == DEPENDENCY_ENHANCED else True
                pert_pred, pert_p1, pert_margin = int(preds[j]), float(probas[j]), float(margins[j])
                ers_result = compare_explanations(orig_shap_vec, shap_mat[j])
                slots[slot] = {
                    **fields,
                    "is_valid": is_valid,
                    "basic_valid": True,
                    "dependency_valid": dep.valid,
                    "dependency_introduced": ",".join(dep.introduced),
                    "input_change_norm": float(change_norm[j]),
                    "invalid_reason": "None" if is_valid else dep.reason(),
                    "perturbed_pred": pert_pred,
                    "perturbed_proba_attack": pert_p1,
                    "perturbed_margin": pert_margin,
                    "prediction_preserved": pert_pred == orig_pred,
                    **evaluate_confidence(
                        orig_pred, pert_pred, float(orig_proba[1]), pert_p1, tolerances,
                        original_margin=orig_margin, perturbed_margin=pert_margin,
                        margin_tolerances=m_tolerances,
                    ),
                    "ers": ers_result["ers"],
                    "l1_distance": ers_result["l1_distance"],
                    "magnitude": ers_result["magnitude"],
                    "cosine": ers_result["cosine"],
                    "top5_overlap": ers_result["top5_overlap"],
                    "top5_tie": ers_result["top5_tie"],
                    "perturbed_shap_vec": shap_mat[j].tolist(),
                }

        perturbation_records: List[Dict[str, Any]] = slots  # type: ignore[assignment]

        valid = [r for r in perturbation_records if r["is_valid"]]
        attempted_count = len(perturbation_records)
        valid_count = len(valid)
        basic_valid_count = sum(1 for r in perturbation_records if r["basic_valid"])
        dependency_failed = [r for r in perturbation_records if r["dependency_valid"] is False]
        preserved_count = sum(1 for r in valid if r["prediction_preserved"])
        altered_count = valid_count - preserved_count
        preservation_rate = safe_rate(preserved_count, valid_count)

        rule_counts: Dict[str, int] = {}
        for r in dependency_failed:
            for rid in r["dependency_introduced"].split(","):
                rule_counts[rid] = rule_counts.get(rid, 0) + 1

        # Filter qualifying results for robustness analysis
        if confidence_tolerance is not None:
            conf_key = (tolerance_key if confidence_scale == SCALE_PROBABILITY
                        else margin_tolerance_key)(float(confidence_tolerance))
            qualifying = [r for r in valid if r[conf_key]]
        elif only_preserve_predictions:
            qualifying = [r for r in valid if r["prediction_preserved"]]
        else:
            qualifying = list(valid)

        ers_scores = [q["ers"] for q in qualifying if q["ers"] is not None]

        mean_ers = float(np.mean(ers_scores)) if ers_scores else None
        median_ers = float(np.median(ers_scores)) if ers_scores else None
        std_ers = float(np.std(ers_scores, ddof=1)) if len(ers_scores) > 1 else None  # sample std; N/A for n < 2

        return {
            "feature_name": feature_name,
            "feature_group": group,
            "strategy": strategy,
            "dependency_level": dependency_level,
            "perturbation_mode": perturbation_mode,
            "original_value": orig_val,
            "original_pred": orig_pred,
            "original_proba_attack": float(orig_proba[1]),
            "original_margin": orig_margin,
            "original_shap_vector": orig_shap_vec.tolist(),
            "baseline_rule_violations": baseline_violations,
            "attempted_count": attempted_count,
            "invalid_count": attempted_count - valid_count,
            "basic_valid_count": basic_valid_count,
            "dependency_failed_count": len(dependency_failed),
            "dependency_pass_rate": safe_rate(basic_valid_count - len(dependency_failed), basic_valid_count),
            "dependency_rule_counts": dict(sorted(rule_counts.items(), key=lambda kv: -kv[1])),
            "valid_count": valid_count,
            "preserved_count": preserved_count,
            "altered_count": altered_count,
            "preservation_rate": preservation_rate,
            "qualifying_count": len(qualifying),
            "ers_scores": ers_scores,
            "mean_ers": mean_ers,
            "median_ers": median_ers,
            "std_ers": std_ers,
            "confidence_tolerance": confidence_tolerance,
            "confidence_scale": confidence_scale,
            "confidence_tolerances": tolerances,
            "margin_tolerances": m_tolerances,
            "confidence_profile": build_confidence_profile(perturbation_records, tolerances, m_tolerances),
            "perturbation_records": perturbation_records,
        }
