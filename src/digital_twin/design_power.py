"""Sample-size adequacy simulations (Chapter 3, Appendix A.1-A.2).

A.1  RQ1 precision: mean 95% CI half-width of the macro-F1 difference (classifier vs
     majority rule) for a classifier tuned to the .90 benchmark on the real held-out
     label sequence, under four resampling schemes.
A.2  RQ2 power: joint power for H2a-1 (all five dimensions) and pairwise power for H2a-2,
     for a true relative WAPE reduction rho imposed as patchy skill on moving-block
     pseudo-datasets of the real held-out series.

These describe the design, not the fitted models. They need only the data.
"""
import numpy as np
from scipy.optimize import brentq

from . import bootstrap as bs
from .rq1_classification import confusion_columns, delta_f1_stat
from .rq2_prediction import wape, wape_diff_stat


# --- A.1 ------------------------------------------------------------------------------

def expected_macro_f1(eps: float, n1: int, n0: int) -> float:
    tp1, fn1, fp1, tp0 = n1 * (1 - eps), n1 * eps, n0 * eps, n0 * (1 - eps)
    f1_1 = 2 * tp1 / (2 * tp1 + fp1 + fn1)
    f1_0 = 2 * tp0 / (2 * tp0 + fn1 + fp1)
    return (f1_0 + f1_1) / 2


def solve_flip_rate(y: np.ndarray, target: float = 0.90) -> float:
    n1 = int(y.sum()); n0 = len(y) - n1
    return float(brentq(lambda e: expected_macro_f1(e, n1, n0) - target, 1e-6, 0.5))


def rq1_precision(y: np.ndarray, apps: np.ndarray, n_rep: int = 200, n_boot: int = 1_000,
                  blocks=(13, 104), seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    eps = solve_flip_rate(y)
    ref = np.zeros_like(y)                                  # training-majority rule: all CN
    widths = {f"block_{b}": [] for b in blocks} | {"application_cluster": [], "instance_level": []}
    for r in range(n_rep):
        pred = np.where(rng.random(len(y)) < eps, 1 - y, y)
        cols = np.hstack([confusion_columns(y, pred), confusion_columns(y, ref)])
        s = int(rng.integers(1 << 31))
        for b in blocks:
            res = bs.bootstrap_ci(cols, delta_f1_stat, b, n_boot, s)
            widths[f"block_{b}"].append((res["ci_high"] - res["ci_low"]) / 2)
        res = bs.bootstrap_ci(cols, delta_f1_stat, 1, n_boot, s, clusters=apps)
        widths["application_cluster"].append((res["ci_high"] - res["ci_low"]) / 2)
        res = bs.bootstrap_ci(cols, delta_f1_stat, 1, n_boot, s)
        widths["instance_level"].append((res["ci_high"] - res["ci_low"]) / 2)
    return {
        "n": int(len(y)), "hn_share": float(y.mean()), "flip_rate": eps,
        "mean_half_width": {k: float(np.mean(v)) for k, v in widths.items()},
        "majority_macro_f1": _majority_f1(y),
        "expected_gap_vs_majority": 0.90 - _majority_f1(y),
    }


def _majority_f1(y):
    from .rq1_classification import macro_f1_from_counts
    return float(macro_f1_from_counts(confusion_columns(y, np.zeros_like(y)).sum(0, keepdims=True))[0])


# --- A.2 ------------------------------------------------------------------------------

def handled_share(y, p, o, rho):
    """pi_d = rho x W_p / (W_p - W_o): a forecast equal to o in a fraction pi_d of
    sequences (p otherwise) has expected WAPE (1 - rho) x W_p."""
    w_p, w_o = wape(y, p), wape(y, o)
    with np.errstate(divide="ignore", invalid="ignore"):
        pi = rho * w_p / (w_p - w_o)
    return np.clip(np.nan_to_num(pi, nan=1.0, posinf=1.0), 0, 1), w_p, w_o


def _mbb_positions(n, L, rng):
    n_full, rem = divmod(n, L)
    starts = rng.integers(0, n - L + 1, size=n_full)
    idx = (starts[:, None] + np.arange(L)).ravel()
    if rem:
        s = rng.integers(0, n - rem + 1)
        idx = np.concatenate([idx, np.arange(s, s + rem)])
    return idx


def rq2_power(y, p, o, rhos=(0.025, 0.05, 0.10), n_pseudo=200, n_boot=300, gen_block=104,
              test_blocks=(13, 104), dims=None, mode="h2a1", seed=0) -> dict:
    """mode='h2a1': success when the CI upper bound of WAPE(f) - WAPE(p) is < 0 for every
    dimension (joint). mode='h2a2': single dimension(s), success when the lower bound of
    WAPE(p) - WAPE(f) is > 0."""
    rng = np.random.default_rng(seed)
    dims = list(range(y.shape[1])) if dims is None else list(dims)
    out = {}
    for rho in rhos:
        pi, w_p, w_o = handled_share(y, p, o, rho)
        res = {}
        for dep in (["independent", "shared"] if mode == "h2a1" else ["independent"]):
            for L in test_blocks:
                succ = []
                for _ in range(n_pseudo):
                    pos = _mbb_positions(len(y), gen_block, rng)
                    yy, pp, oo = y[pos], p[pos], o[pos]
                    u = rng.random(len(pos)) if dep == "shared" else None
                    ok = []
                    for d in dims:
                        h = (u if u is not None else rng.random(len(pos))) < pi[d]
                        f = np.where(h, oo[:, d], pp[:, d])
                        s = int(rng.integers(1 << 31))
                        if mode == "h2a1":
                            cols = np.column_stack([np.abs(yy[:, d] - f), np.abs(yy[:, d] - pp[:, d]), np.abs(yy[:, d])])
                            ci = bs.bootstrap_ci(cols, wape_diff_stat, L, n_boot, s)
                            ok.append(ci["ci_high"] < 0)
                        else:
                            cols = np.column_stack([np.abs(yy[:, d] - pp[:, d]), np.abs(yy[:, d] - f), np.abs(yy[:, d])])
                            ci = bs.bootstrap_ci(cols, wape_diff_stat, L, n_boot, s)
                            ok.append(ci["ci_low"] > 0)
                    succ.append(all(ok))
                share = float(np.mean(succ))
                key = f"{dep}/block_{L}"
                res[key] = ({"one_model": share, "two_models_range": [share ** 2, share]} if mode == "h2a1"
                            else {"power": share})
        out[f"rho_{rho}"] = {"pi": pi[dims].tolist(), "wape_persistence": w_p[dims].tolist(),
                             "wape_oracle": w_o[dims].tolist(), **res}
    return out


def oracle_role_forecast(train, heldout, cols):
    """Training median request vector of each instance's *true* role."""
    med = train.groupby("role")[cols].median()
    return med.loc[heldout["role"]].to_numpy(dtype=float)
