"""
Explanation-similarity metrics (research plan, Phase 6).

All metrics compare an original SHAP vector `a` with a perturbed one `b` that share the
same feature order, explainer configuration and output scale (raw log-odds margin).

    ERS            1 - ||a - b||_1 / (||a||_1 + ||b||_1)            src/ers.py; in [0, 1]
                   (for non-negative vectors this is 1 - Bray-Curtis dissimilarity)
    l1_distance    ||a - b||_1                                      in [0, inf), log-odds units
    cosine         a.b / (||a|| ||b||)                              in [-1, 1]
    topk_overlap   |top_k(a) & top_k(b)| / max(|top_k(a)|, |top_k(b)|)   in [0, 1]

Edge cases (defined, never silently zero):
  * cosine: both vectors zero -> 1.0 (identical explanations); exactly one zero -> None
    (undefined; reported as N/A and counted).
  * top-k sets rank features by |attribution|, excluding exact zeros, so a vector with fewer
    than k non-zero features contributes a smaller set; both sets empty -> 1.0.
  * ties: ranking breaks ties by feature position (deterministic). `topk_tie` is True when a
    tie straddles the k-th position in either vector, i.e. when the set depends on that
    tie-break; those candidates can be excluded or reported separately.
"""

from typing import Dict, Optional, Set, Tuple

import numpy as np

from src.ers import compute_ers
from src.validation import ERSError

TOP_K = 5


def _check(a, b) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ERSError(f"Attribution vectors must be non-empty 1-D arrays of equal length, got {a.shape}, {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ERSError("Attribution vectors must be finite.")
    return a, b


def l1_distance(a, b) -> float:
    a, b = _check(a, b)
    return float(np.abs(a - b).sum())


def cosine_similarity(a, b) -> Optional[float]:
    a, b = _check(a, b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return None
    return float(np.clip(a @ b / (na * nb), -1.0, 1.0))


def top_k_set(v, k: int = TOP_K) -> Tuple[Set[int], bool]:
    """Indices of the k largest |v| (zeros excluded) and whether a tie straddles position k."""
    mag = np.abs(np.asarray(v, dtype=float))
    order = np.lexsort((np.arange(mag.size), -mag))          # by -|v|, then by position
    nonzero = [i for i in order if mag[i] > 0]
    chosen = nonzero[:k]
    tie = len(nonzero) > k and mag[nonzero[k - 1]] == mag[nonzero[k]]
    return set(int(i) for i in chosen), bool(tie)


def top_k_overlap(a, b, k: int = TOP_K) -> Tuple[float, bool]:
    a, b = _check(a, b)
    sa, ta = top_k_set(a, k)
    sb, tb = top_k_set(b, k)
    if not sa and not sb:
        return 1.0, ta or tb
    return len(sa & sb) / max(len(sa), len(sb)), ta or tb


def compare_explanations(a, b, k: int = TOP_K) -> Dict[str, object]:
    """All metrics for one pair of attribution vectors."""
    a, b = _check(a, b)
    ers = compute_ers(a, b)
    overlap, tie = top_k_overlap(a, b, k)
    return {
        "ers": ers["ers"],
        "l1_distance": ers["l1_distance"],
        "magnitude": ers["magnitude"],
        "cosine": cosine_similarity(a, b),
        f"top{k}_overlap": overlap,
        f"top{k}_tie": tie,
    }
