"""
Attack-wise and Feature-wise robustness analysis routines for XAI-IDS.
Analyzes explanation stability across specific intrusion categories (e.g., FTP-Patator, SSH-Patator)
and key network flow features (Destination Port, TCP flags).
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import iqr

from src.config import SYNOPSIS_KEY_ATTACKS, SYNOPSIS_KEY_FEATURES
from src.validation import find_matching_feature, safe_rate


def summarize_robustness_metrics(ers_values: List[float]) -> Dict[str, Optional[float]]:
    """
    Computes rigorous descriptive statistics for a distribution of ERS scores:
    mean, median, standard deviation, interquartile range (IQR), min, max.
    """
    if not ers_values or len(ers_values) == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "iqr": None,
            "min": None,
            "max": None,
        }

    arr = np.asarray(ers_values, dtype=float)
    return {
        "count": len(arr),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else None,  # sample std undefined for n < 2
        "iqr": float(iqr(arr)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


class RobustnessAnalyzer:
    """
    Orchestrates batch robustness evaluation across test records,
    grouping by feature and by original multiclass attack category.
    """

    def __init__(self, perturbation_experiment):
        self.experiment = perturbation_experiment

    def run_feature_wise_suite(
        self,
        X_test: pd.DataFrame,
        feature_list: Optional[List[str]] = None,
        n_samples_per_feature: int = 10,
        n_candidates_per_sample: int = 15,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs standardized perturbation evaluations across specified features.
        Returns detailed summary table and raw perturbation outputs.
        """
        features_to_test = []
        unmatched_features = []
        available_cols = list(X_test.columns)

        target_list = feature_list or SYNOPSIS_KEY_FEATURES

        for target in target_list:
            matched = find_matching_feature(target, available_cols)
            if matched:
                features_to_test.append(matched)
            else:
                unmatched_features.append(target)

        feature_summaries = []
        raw_feature_records = []

        np.random.seed(random_seed)
        # Select representative test records
        eval_indices = np.random.choice(
            len(X_test), 
            size=min(n_samples_per_feature, len(X_test)), 
            replace=False
        )

        for feat in features_to_test:
            all_ers = []
            total_attempted = 0
            total_invalid = 0
            total_valid = 0
            total_preserved = 0

            for idx in eval_indices:
                baseline_record = X_test.iloc[idx]
                res = self.experiment.run_single_feature_experiment(
                    baseline_record=baseline_record,
                    feature_name=feat,
                    strategy="observed_training",
                    n_candidates=n_candidates_per_sample,
                    random_seed=random_seed + int(idx),
                    only_preserve_predictions=True,
                )

                total_attempted += res["attempted_count"]
                total_invalid += res["invalid_count"]
                total_valid += res["valid_count"]
                total_preserved += res["preserved_count"]
                all_ers.extend(res["ers_scores"])

                for prec in res["perturbation_records"]:
                    prec["sample_idx"] = int(idx)
                    prec["target_feature"] = feat
                    raw_feature_records.append(prec)

            pres_rate = safe_rate(total_preserved, total_valid)
            stats = summarize_robustness_metrics(all_ers)

            feature_summaries.append({
                "feature": feat,
                "attempted": total_attempted,
                "invalid": total_invalid,
                "valid": total_valid,
                "preserved": total_preserved,
                "preservation_rate": pres_rate,
                "qualifying_ers_count": stats["count"],
                "mean_ers": stats["mean"],
                "median_ers": stats["median"],
                "std_ers": stats["std"],
                "iqr_ers": stats["iqr"],
                "min_ers": stats["min"],
                "max_ers": stats["max"],
                "raw_ers_list": all_ers,
            })

        return {
            "feature_summaries": feature_summaries,
            "raw_records": raw_feature_records,
            "unmatched_features": unmatched_features,
            "n_records_evaluated": len(eval_indices),
        }

    def run_attack_wise_suite(
        self,
        X_test: pd.DataFrame,
        y_raw_test: pd.Series,
        target_feature: str,
        target_attacks: Optional[List[str]] = None,
        max_samples_per_attack: int = 15,
        n_candidates: int = 15,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs comparative perturbation robustness analysis across specific attack categories
        (e.g., FTP-Patator vs SSH-Patator vs BENIGN).
        """
        attacks_to_test = target_attacks or SYNOPSIS_KEY_ATTACKS
        available_attacks = list(y_raw_test.unique())

        attack_summaries = []
        unavailable_attacks = []
        raw_attack_records = []

        for attack_name in attacks_to_test:
            # Check availability
            mask = (y_raw_test == attack_name)
            match_count = int(mask.sum())

            if match_count == 0:
                unavailable_attacks.append({
                    "attack_name": attack_name,
                    "status": "Unavailable in test partition",
                })
                continue

            # Select sample records from this specific attack
            indices = np.where(mask.values)[0]
            np.random.seed(random_seed)
            selected_indices = np.random.choice(
                indices,
                size=min(max_samples_per_attack, len(indices)),
                replace=False,
            )

            all_ers = []
            total_attempted = 0
            total_invalid = 0
            total_valid = 0
            total_preserved = 0

            for s_idx in selected_indices:
                baseline_record = X_test.iloc[s_idx]
                res = self.experiment.run_single_feature_experiment(
                    baseline_record=baseline_record,
                    feature_name=target_feature,
                    strategy="observed_training",
                    n_candidates=n_candidates,
                    random_seed=random_seed + int(s_idx),
                    only_preserve_predictions=True,
                )

                total_attempted += res["attempted_count"]
                total_invalid += res["invalid_count"]
                total_valid += res["valid_count"]
                total_preserved += res["preserved_count"]
                all_ers.extend(res["ers_scores"])

                for prec in res["perturbation_records"]:
                    prec["sample_idx"] = int(s_idx)
                    prec["attack_category"] = attack_name
                    raw_attack_records.append(prec)

            pres_rate = safe_rate(total_preserved, total_valid)
            stats = summarize_robustness_metrics(all_ers)

            attack_summaries.append({
                "attack_category": attack_name,
                "total_available_in_test": match_count,
                "evaluated_samples": len(selected_indices),
                "target_feature": target_feature,
                "attempted": total_attempted,
                "valid": total_valid,
                "preserved": total_preserved,
                "preservation_rate": pres_rate,
                "qualifying_ers_count": stats["count"],
                "mean_ers": stats["mean"],
                "median_ers": stats["median"],
                "std_ers": stats["std"],
                "iqr_ers": stats["iqr"],
                "min_ers": stats["min"],
                "max_ers": stats["max"],
                "raw_ers_list": all_ers,
            })

        return {
            "attack_summaries": attack_summaries,
            "unavailable_attacks": unavailable_attacks,
            "raw_records": raw_attack_records,
            "target_feature": target_feature,
        }
