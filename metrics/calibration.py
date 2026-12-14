"""Length balancing and bootstrap replicates for the difference of differences.

Length is balanced by reweighting. Both item sets are split into ten bins at the deciles of their
pooled byte lengths, and in each bin both sets carry total weight equal to the smaller set's count
there, spread evenly over the bin's items. That is the average over every random decile matching
(each bin subsampled to the smaller count, the rule until 2026-12-12), so the estimate involves no
random draw and keeps every item.

Items are resampled with replacement within each set, independently across sets, and the weights
are recomputed in every replicate. Within a set the same draws serve both models, so per-item
target-minus-reference differences stay paired, and calls with the same set sizes and seed get the
same draws, so comparisons on the same items are paired too.
"""

import numpy as np

BOOTSTRAP_SEED = 20260917
N_BOOTSTRAP = 10_000
CHUNK = 500  # replicates drawn at a time; part of the random stream
N_BINS = 10
CI_PERCENTILES = (2.5, 97.5)


def length_bins(bytes_a: np.ndarray, bytes_b: np.ndarray, n_bins: int = N_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Each item's length bin, cut at the quantiles of the pooled byte lengths (bins are [lo, hi))."""
    edges = np.quantile(np.concatenate([bytes_a, bytes_b]), np.linspace(0, 1, n_bins + 1))[1:-1]
    return np.searchsorted(edges, bytes_a, side="right"), np.searchsorted(edges, bytes_b, side="right")


def balance(ca: np.ndarray, cb: np.ndarray, bins: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Length-balancing item weights for rows of item multiplicities, ca (r, n_a) and cb (r, n_b):
    ones for the sample itself, resample counts for bootstrap replicates. In each bin both sets get
    the smaller set's count as total weight, spread evenly over the bin's items; rows sum to 1."""
    bin_a, bin_b = bins
    k = int(max(bin_a.max(), bin_b.max())) + 1
    na, nb = ca @ np.eye(k)[bin_a], cb @ np.eye(k)[bin_b]  # (r, k): items per bin
    m = np.minimum(na, nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        wa = ca * np.where(na > 0, m / na, 0)[:, bin_a]
        wb = cb * np.where(nb > 0, m / nb, 0)[:, bin_b]
    total = m.sum(1, keepdims=True)
    return wa / total, wb / total


def resamples(n_a: int, n_b: int, seed: int = BOOTSTRAP_SEED):
    """Bootstrap resample counts for two item sets, CHUNK replicates at a time."""
    rng = np.random.default_rng(seed)
    for start in range(0, N_BOOTSTRAP, CHUNK):
        c = min(CHUNK, N_BOOTSTRAP - start)
        yield (rng.multinomial(n_a, np.full(n_a, 1 / n_a), size=c),
               rng.multinomial(n_b, np.full(n_b, 1 / n_b), size=c))


def did(a: np.ndarray, b: np.ndarray, bins: tuple | None = None, seed: int = BOOTSTRAP_SEED):
    """Weighted mean of a minus weighted mean of b, per column, and its N_BOOTSTRAP replicates.

    a, b: per-item values on the benchmark and on its counterpart, e.g. target minus reference. With
    bins (from length_bins) the weights balance length; without, every item counts once."""
    def est(ca, cb):
        if bins is None:
            wa, wb = ca / ca.sum(1, keepdims=True), cb / cb.sum(1, keepdims=True)
        else:
            wa, wb = balance(ca, cb, bins)
        return wa @ a - wb @ b
    point = est(np.ones((1, len(a))), np.ones((1, len(b))))[0]
    return point, np.concatenate([est(ca, cb) for ca, cb in resamples(len(a), len(b), seed)])


def ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, CI_PERCENTILES, axis=0)
    return float(lo), float(hi)


def excludes_zero(lo: float, hi: float) -> bool:
    return lo > 0 or hi < 0
