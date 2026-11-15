"""Dependence-aware resampling shared by RQ1 and RQ2 (Chapter 3, Data Analysis Plan).

Every confirmatory statistic in the chapter is a smooth function of *sums* of
per-observation quantities: macro F1 is a function of confusion-matrix counts and a
WAPE difference is a ratio of absolute-error sums. So a resample needs only per-block
sums, which a cumulative sum gives in O(1) per block. That keeps 10,000 paired
resamples cheap.

Moving-block bootstrap (Kunsch, 1989): the series is cut into ceil(n / L) blocks of
consecutive observations (n // L full blocks plus one partial block holding the
remainder), and block starts are drawn uniformly. The same start indices are used for
every column, so the resampling is *paired* across the predictors being compared.
"""
from typing import Callable

import numpy as np

from .config import CI_LEVEL, MAX_BLOCK_LENGTH, MIN_BLOCK_LENGTH, N_BOOTSTRAP

StatFn = Callable[[np.ndarray], np.ndarray]   # (B, k) column sums -> (B,) statistic


def _window_sums(cs: np.ndarray, length: int) -> np.ndarray:
    """Sums of every length-`length` window. cs is the (n+1, k) prefix sum."""
    return cs[length:] - cs[:-length]


def moving_block_sums(
    values: np.ndarray, block_length: int, n_boot: int, rng: np.random.Generator, chunk: int = 1_000,
) -> np.ndarray:
    """Return (n_boot, k) column sums of moving-block resamples of `values` (n, k)."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n, k = values.shape
    L = int(max(1, min(block_length, n)))
    n_full, rem = divmod(n, L)
    cs = np.vstack([np.zeros((1, k)), np.cumsum(values, axis=0)])
    full = _window_sums(cs, L)                       # (n - L + 1, k)
    part = _window_sums(cs, rem) if rem else None    # (n - rem + 1, k)

    out = np.empty((n_boot, k))
    for lo in range(0, n_boot, chunk):
        b = min(chunk, n_boot - lo)
        starts = rng.integers(0, n - L + 1, size=(b, n_full))
        sums = full[starts].sum(axis=1)
        if part is not None:
            sums += part[rng.integers(0, n - rem + 1, size=b)]
        out[lo:lo + b] = sums
    return out


def cluster_sums(values: np.ndarray, clusters: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Return (n_boot, k) column sums of a cluster bootstrap (whole clusters resampled)."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    g = inv.max() + 1
    per_cluster = np.zeros((g, values.shape[1]))
    np.add.at(per_cluster, inv, values)
    draws = rng.integers(0, g, size=(n_boot, g))
    counts = np.zeros((n_boot, g))
    np.add.at(counts, (np.repeat(np.arange(n_boot), g), draws.ravel()), 1.0)
    return counts @ per_cluster


def percentile_ci(samples: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    a = (1 - level) / 2 * 100
    return float(np.percentile(samples, a)), float(np.percentile(samples, 100 - a))


def bootstrap_ci(
    values: np.ndarray, stat_fn: StatFn, block_length: int, n_boot: int = N_BOOTSTRAP,
    seed: int = 0, clusters: np.ndarray | None = None, level: float = CI_LEVEL,
) -> dict:
    """Percentile interval for stat_fn(sums). `clusters` switches to a cluster bootstrap;
    block_length=1 gives the instance-level (independence) reference."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    point = float(stat_fn(values.sum(axis=0, keepdims=True))[0])
    if clusters is not None:
        sums = cluster_sums(values, clusters, n_boot, rng)
    else:
        sums = moving_block_sums(values, block_length, n_boot, rng)
    lo, hi = percentile_ci(stat_fn(sums), level)
    return {"estimate": point, "ci_low": lo, "ci_high": hi, "block_length": block_length if clusters is None else None}


# --- block-length rule ---------------------------------------------------------------

def correlogram_truncation_lag(x: np.ndarray, c: float = 2.0) -> int:
    """Politis (2003) / Politis & White (2004) empirical rule: the smallest lag m such
    that the next K_N autocorrelations are all within c * sqrt(log10(n) / n)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    denom = float(x @ x)
    if n < 3 or denom <= 0:
        return 0
    k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    max_lag = min(n - 1, MAX_BLOCK_LENGTH * 2 + k_n)
    acf = np.array([float(x[:-h] @ x[h:]) / denom for h in range(1, max_lag + 1)])
    bound = c * np.sqrt(np.log10(n) / n)
    small = np.abs(acf) < bound
    for m in range(0, max_lag - k_n + 1):
        if small[m:m + k_n].all():
            return m
    return max_lag


def block_length_rule(series: list[np.ndarray]) -> dict:
    """Chapter 3: block length = max(13, 2 x truncation lag), using the maximum lag over
    the supplied paired-loss-difference series, capped at 104."""
    lags = [correlogram_truncation_lag(s) for s in series]
    m = max(lags) if lags else 0
    return {"truncation_lag": int(m), "block_length": int(min(MAX_BLOCK_LENGTH, max(MIN_BLOCK_LENGTH, 2 * m)))}


def ci_decision(ci_low: float, ci_high: float) -> dict:
    """Two-tailed decision rule used throughout RQ1/RQ2: H0 rejected when the CI
    excludes 0; the anticipated (positive) direction is supported only if it lies
    entirely above 0."""
    rejected = bool(ci_low > 0 or ci_high < 0)
    return {
        "h0_rejected": rejected,
        "direction": "anticipated" if ci_low > 0 else ("contradicts" if ci_high < 0 else "none"),
        "supported": bool(ci_low > 0),
    }
