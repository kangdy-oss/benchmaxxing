"""Length matching and bootstrap confidence intervals for the difference of differences.

Length is controlled by decile matching: the two item sets are binned by byte length and
each bin is subsampled to equal counts. Items are resampled with replacement within each set,
independently across sets; within a set the same draws serve both models, so per-item
target-minus-reference differences stay paired.
"""

import numpy as np

BOOTSTRAP_SEED = 20260917
N_BOOTSTRAP = 10_000
CI_PERCENTILES = (2.5, 97.5)


def length_matched_indices(
    bytes_a: np.ndarray, bytes_b: np.ndarray, n_bins: int = 10, seed: int = BOOTSTRAP_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified length matching: bin by n_bytes, keep min(count) items per bin.

    Bin edges come from the pooled byte-length quantiles. Returns the kept index
    arrays for a and b, which have equal length and equal per-bin counts.
    """
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([bytes_a, bytes_b])
    edges = np.quantile(pooled, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    keep_a, keep_b = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx_a = np.flatnonzero((bytes_a >= lo) & (bytes_a < hi))
        idx_b = np.flatnonzero((bytes_b >= lo) & (bytes_b < hi))
        n = min(len(idx_a), len(idx_b))
        if n == 0:
            continue
        keep_a.append(rng.choice(idx_a, n, replace=False))
        keep_b.append(rng.choice(idx_b, n, replace=False))
    return np.sort(np.concatenate(keep_a)), np.sort(np.concatenate(keep_b))


def ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, CI_PERCENTILES, axis=0)
    return float(lo), float(hi)


def excludes_zero(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0
