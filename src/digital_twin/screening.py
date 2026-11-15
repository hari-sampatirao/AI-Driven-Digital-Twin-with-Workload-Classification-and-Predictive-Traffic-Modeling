"""Preliminary screening (Chapter 3, Data Analysis Plan): IQR outlier flags (retained
when plausible), Augmented Dickey-Fuller stationarity (RevIN is the planned response),
VIF predictor redundancy, and ACF plots of the RQ2 paired loss differences."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR, RESOURCE_COLS, RQ1_FEATURES
from .eda import save_fig


def iqr_outliers(df: pd.DataFrame, cols=RQ1_FEATURES) -> dict:
    out = {}
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        flag = (df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)
        out[c] = {"n_flagged": int(flag.sum()), "share": float(flag.mean()), "action": "retained (plausible workloads)"}
    return out


def adf_tests(train: pd.DataFrame, cols=RESOURCE_COLS) -> dict:
    from statsmodels.tsa.stattools import adfuller
    out = {}
    for c in cols:
        x = train[c].to_numpy(dtype=float)
        if np.ptp(x) == 0:
            out[c] = {"statistic": None, "p_value": None, "note": "constant series"}
            continue
        stat, p, *_ = adfuller(x, autolag="AIC")
        out[c] = {"statistic": float(stat), "p_value": float(p), "stationary_at_05": bool(p < 0.05)}
    return out


def vif(train: pd.DataFrame, cols=RQ1_FEATURES) -> dict:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = train[cols].to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    X = np.column_stack([np.ones(len(X)), X])
    vals = {}
    for i, c in enumerate(cols, start=1):
        try:
            v = float(variance_inflation_factor(X, i))
        except Exception:
            v = float("inf")
        vals[c] = v if np.isfinite(v) else None
    return vals


def run(train: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> dict:
    return {
        "iqr_outliers": iqr_outliers(train),
        "adf": adf_tests(train),
        "vif": vif(train),
        "note": "Homoscedasticity is not assessed: the bootstrap comparisons do not require it.",
    }


def plot_loss_difference_acf(series: dict[str, np.ndarray], output_dir: Path = FIGURES_DIR, nlags: int = 120) -> Path:
    from statsmodels.tsa.stattools import acf
    names = list(series)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.2 * len(names)), squeeze=False)
    for ax, n in zip(axes[:, 0], names):
        x = series[n]
        r = acf(x, nlags=min(nlags, len(x) - 1), fft=True) if np.ptp(x) > 0 else np.zeros(nlags + 1)
        ax.bar(range(len(r)), r, width=0.8, color="#3b6ea5")
        bound = 2 * np.sqrt(np.log10(len(x)) / len(x))
        ax.axhline(bound, ls="--", color="grey", lw=0.8); ax.axhline(-bound, ls="--", color="grey", lw=0.8)
        ax.set_title(f"ACF of paired loss difference: {n}", fontsize=9)
    return save_fig("screening_loss_difference_acf.png", output_dir)
