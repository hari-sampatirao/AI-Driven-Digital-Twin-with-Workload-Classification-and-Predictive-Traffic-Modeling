import numpy as np


def revin_fit(X: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample, per-channel mean/std computed over the window (time) axis.

    X: (N, window, C). Returns mean, std each shaped (N, 1, C), computed from the
    input window only so no target information leaks into the normalization stats
    (Kim et al., 2021 — Reversible Instance Normalization).
    """
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + eps
    return mean, std


def revin_normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def revin_denormalize(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """y: (N, C); mean/std: (N, 1, C) from revin_fit — squeezed to (N, C)."""
    return y * std[:, 0, :] + mean[:, 0, :]
