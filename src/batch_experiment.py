"""
Batch perturbation experiments over many test records (research plan, Phases 4 and 7).

For every selected record and feature, the same candidate values are applied twice:
  single  - only the target feature changes
  coupled - the target changes and dependent features are adjusted (coupled_perturbation)
Both runs log the basic check, the dependency rules, label/confidence preservation on both
scales and ERS for every candidate. Experiment conditions E1-E4 are then derived from this
one table (see robustness_profiles), so all conditions are compared on identical records and
identical candidate values.

One output row per candidate. SHAP vectors are not stored (size); everything needed for
the profiles is.
"""

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.perturbation import PerturbationExperiment, MODE_SINGLE, MODE_COUPLED, DEPENDENCY_ENHANCED
from src.validation import PerturbationError

# A spread of features across the timing / size / rate / count groups, plus two
# features no dependency rule ties to anything else (port, TCP window).
DEFAULT_FEATURES = (
    "Flow Duration", "Flow IAT Mean", "Fwd IAT Total",
    "Total Length of Fwd Packets", "Fwd Packet Length Max", "Packet Length Mean",
    "Flow Bytes/s", "Flow Packets/s",
    "Total Fwd Packets", "Total Backward Packets",
    "Destination Port", "Init_Win_bytes_forward",
)


@dataclass
class BatchConfig:
    features: Sequence[str] = DEFAULT_FEATURES
    records_per_class: int = 50
    n_candidates: int = 10
    strategy: str = "observed_training"
    modes: Sequence[str] = (MODE_SINGLE, MODE_COUPLED)
    random_seed: int = 42
    correctly_classified_only: bool = True

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["features"] = list(d["features"])
        d["modes"] = list(d["modes"])
        return d


def select_records(
    y_raw: pd.Series,
    per_class: int,
    random_seed: int,
    eligible_mask: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Up to `per_class` record positions per true class, drawn without replacement.
    Returns a frame with columns record_pos, true_class (sorted by class, then position)."""
    rng = np.random.RandomState(random_seed)
    y = pd.Series(np.asarray(y_raw).astype(str))
    rows = []
    for cls in sorted(y.unique()):
        pos = np.flatnonzero((y == cls).to_numpy() & (eligible_mask if eligible_mask is not None else True))
        take = pos if len(pos) <= per_class else rng.choice(pos, size=per_class, replace=False)
        rows += [{"record_pos": int(p), "true_class": cls} for p in sorted(take)]
    return pd.DataFrame(rows, columns=["record_pos", "true_class"])


_DROP = ("perturbed_shap_vec",)


def run_batch(
    experiment: PerturbationExperiment,
    X_test: pd.DataFrame,
    y_raw_test: pd.Series,
    config: BatchConfig = BatchConfig(),
    progress: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Runs every (record, feature, mode) combination. Returns one row per candidate."""
    missing = [f for f in config.features if f not in X_test.columns]
    if missing:
        raise PerturbationError(f"Features not in the data: {missing}")
    for m in config.modes:
        if m not in (MODE_SINGLE, MODE_COUPLED):
            raise PerturbationError(f"Unknown mode '{m}'")

    mask = None
    if config.correctly_classified_only:
        y_true = (pd.Series(np.asarray(y_raw_test).astype(str)).str.lower() != "benign").astype(int).to_numpy()
        mask = np.asarray(experiment.model_trainer.predict(X_test)).astype(int) == y_true
    chosen = select_records(y_raw_test, config.records_per_class, config.random_seed, mask)

    rows: List[Dict] = []
    total = len(chosen) * len(config.features) * len(config.modes)
    done = 0
    for _, rec in chosen.iterrows():
        baseline = X_test.iloc[rec.record_pos]
        for f_idx, feature in enumerate(config.features):
            # identical seed for both modes -> identical candidate values
            seed = config.random_seed + 1000 * rec.record_pos + f_idx
            for mode in config.modes:
                res = experiment.run_single_feature_experiment(
                    baseline_record=baseline, feature_name=feature, strategy=config.strategy,
                    n_candidates=config.n_candidates, random_seed=seed,
                    perturbation_mode=mode, dependency_level=DEPENDENCY_ENHANCED,
                    only_preserve_predictions=False,
                )
                for c_idx, r in enumerate(res["perturbation_records"]):
                    row = {k: v for k, v in r.items() if k not in _DROP}
                    row.update({
                        "record_pos": int(rec.record_pos),
                        "true_class": rec.true_class,
                        "perturbation_mode": mode,
                        "candidate_idx": c_idx,
                        "baseline_rule_violations": ",".join(res["baseline_rule_violations"]),
                    })
                    rows.append(row)
                done += 1
                if progress:
                    progress(done, total)
    out = pd.DataFrame(rows)
    out.attrs["config"] = config.to_dict()
    return out
