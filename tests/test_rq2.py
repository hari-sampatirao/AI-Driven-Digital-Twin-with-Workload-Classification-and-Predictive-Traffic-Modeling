from pathlib import Path

import numpy as np
import pandas as pd

from digital_twin.config import RESOURCE_COLS
from digital_twin.revin import revin_denormalize, revin_fit, revin_normalize
from digital_twin.rq2_prediction import build_tensors, make_sequences, mape_nonzero, run, wape


def test_make_sequences_targets_next_instance():
    data = np.arange(50 * 3).reshape(50, 3).astype(float)
    X, y = make_sequences(data, data[:, :2], window=5)
    assert X.shape == (45, 5, 3) and y.shape == (45, 2)
    assert np.array_equal(X[0], data[0:5]) and np.array_equal(y[0], data[5, :2])


def test_wape_and_mape():
    a = np.array([[1.0, 0.0], [3.0, 0.0], [4.0, 2.0]])
    p = np.array([[2.0, 1.0], [3.0, 0.0], [2.0, 2.0]])
    assert np.allclose(wape(a, p)[0], 3 / 8 * 100)
    m = mape_nonzero(a, p, undefined_dims=())
    assert np.isclose(m[1], 0.0)                     # only the non-zero actual counts
    assert mape_nonzero(a, p, undefined_dims=(1,))[1] is None


def test_revin_roundtrip():
    X = np.random.default_rng(0).uniform(0, 1, size=(10, 6, 3))
    mean, std = revin_fit(X)
    assert np.allclose(revin_normalize(X, mean, std) * std + mean, X)
    y = X[:, -1, :]
    assert np.allclose(revin_denormalize((y - mean[:, 0, :]) / std[:, 0, :], mean, std), y)


def test_keras_revin_leaves_class_channel_unnormalized():
    from digital_twin.revin import keras_layers
    RevINNormalize, _ = keras_layers()
    x = np.random.default_rng(0).uniform(size=(4, 12, 6)).astype("float32")
    x[..., 5] = 1.0
    xn, mean, std = RevINNormalize(n_norm=5)(x)
    xn = np.asarray(xn)
    assert np.allclose(xn[..., 5], 1.0)
    assert np.allclose(xn[..., :5].mean(axis=1), 0, atol=1e-5)


def test_tensors_alignment_and_persistence(synthetic_train_test):
    train, test = synthetic_train_test
    t = build_tensors(train, test, np.zeros(len(train)), np.zeros(len(test)), window_size=4)
    assert len(t["X_te"]) == len(test) == len(t["y_te_real"])
    stream = pd.concat([train, test])[RESOURCE_COLS].to_numpy(dtype=float)
    assert np.allclose(t["persist_te"][1:], t["y_te_real"][:-1])       # persistence = previous request
    assert np.allclose(t["persist_te"][0], stream[len(train) - 1])
    assert t["n_fit"] + t["n_val"] == len(train) - 4


def test_rq2_run_smoke(synthetic_train_test, tmp_path: Path):
    train, test = synthetic_train_test
    rng = np.random.default_rng(1)
    out = run(train, test, rng.integers(0, 2, len(train)), rng.integers(0, 2, len(test)),
              output_dir=tmp_path, window_size=4, seeds=[42, 43], epochs=1, batch_size=32, n_boot=200)
    r = out["results"]
    assert r["n_seeds"] == 2 and r["primary_seed"] == 42
    assert len(r["h2a1"]["pairs"]) == 10
    assert r["h2a1"]["supported"] == all(p["ci_high"] < 0 for p in r["h2a1"]["pairs"].values())
    assert r["h2a2"]["supported"] == (r["h2a2"]["ci_low"] > 0)
    assert r["metrics_primary_seed"]["LSTM"]["mape"][1] is None      # GPU MAPE undefined
    assert r["layer3_forecaster"] in ("LSTM", "iTransformer")
    assert set(r["wilcoxon_sensitivity"]) == {"stride_13", "stride_26", "stride_52"}
    assert out["forecast_test"].shape == (len(test), 5) and (out["forecast_test"] >= 0).all()
    assert (tmp_path / "rq2_wape_comparison.png").exists()
