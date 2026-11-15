"""Reversible Instance Normalization (Kim et al., 2021).

Inputs are normalized by each look-back window's own mean/SD and forecasts are
denormalized by the same statistics, inside the network, so the training loss is
computed on the denormalized forecast (in MinMax units). Only the resource channels
are normalized; the nominal workload_class channel passes through unchanged, because
standardizing a 0/1 indicator by its window statistics would erase it whenever the
window is single-class.
"""
import numpy as np

EPS = 1e-5


def revin_fit(X: np.ndarray, eps: float = EPS) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample, per-channel mean/SD over the window axis. X: (N, window, C)."""
    mean = X.mean(axis=1, keepdims=True)
    std = np.sqrt(X.var(axis=1, keepdims=True) + eps)
    return mean, std


def revin_normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def revin_denormalize(y: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """y: (N, C); mean/std: (N, 1, C) from revin_fit."""
    return y * std[:, 0, :] + mean[:, 0, :]


def keras_layers():
    """Build the Keras RevIN layers lazily so importing this module needs no TensorFlow."""
    import keras
    from keras import ops

    class RevINNormalize(keras.layers.Layer):
        def __init__(self, n_norm: int, eps: float = EPS, **kw):
            super().__init__(**kw)
            self.n_norm, self.eps = n_norm, eps

        def call(self, x):
            res, rest = x[..., :self.n_norm], x[..., self.n_norm:]
            mean = ops.mean(res, axis=1, keepdims=True)
            std = ops.sqrt(ops.var(res, axis=1, keepdims=True) + self.eps)
            return ops.concatenate([(res - mean) / std, rest], axis=-1), mean[:, 0, :], std[:, 0, :]

        def get_config(self):
            return {**super().get_config(), "n_norm": self.n_norm, "eps": self.eps}

    class RevINDenormalize(keras.layers.Layer):
        def call(self, inputs):
            y, mean, std = inputs
            return y * std + mean

    return RevINNormalize, RevINDenormalize
