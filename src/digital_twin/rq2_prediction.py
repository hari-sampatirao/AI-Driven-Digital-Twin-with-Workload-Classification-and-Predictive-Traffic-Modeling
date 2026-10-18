from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import wilcoxon
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, GlobalAveragePooling1D, Input,
    LayerNormalization, MultiHeadAttention, Permute,
)
from tensorflow.keras.models import Model, Sequential

from .config import FIGURES_DIR, MAPE_THRESHOLD, RESOURCE_COLS, RESOURCE_NAMES, SEEDS, WINDOW_SIZE
from .eda import save_fig
from .revin import revin_fit, revin_normalize


def make_sequences(data: np.ndarray, target: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i])
        y.append(target[i])
    return np.array(X), np.array(y)


def mape_per_dim(actual: np.ndarray, predicted: np.ndarray, zero_thresh: float = 0.02) -> np.ndarray:
    mapes = []
    for i in range(actual.shape[1]):
        mask = np.abs(actual[:, i]) >= zero_thresh
        if mask.sum() == 0:
            mapes.append(np.nan)
        else:
            ape = np.abs((actual[mask, i] - predicted[mask, i]) / np.abs(actual[mask, i])) * 100
            mapes.append(float(np.mean(ape)))
    return np.array(mapes)


def build_lstm(window: int, n_in: int, n_out: int) -> Sequential:
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(window, n_in)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(n_out),
    ])
    return model


def build_itransformer(
    window: int, n_in: int, n_out: int, d_model: int = 128, n_heads: int = 4, ff_dim: int = 256, n_layers: int = 2
) -> Model:
    inp = Input(shape=(window, n_in))
    x = Permute((2, 1))(inp)
    x = Dense(d_model)(x)
    x = LayerNormalization()(x)
    for _ in range(n_layers):
        attn = MultiHeadAttention(num_heads=n_heads, key_dim=d_model // n_heads, dropout=0.1)(x, x)
        x = LayerNormalization()(x + attn)
        ff = Dense(ff_dim, activation="gelu")(x)
        ff = Dropout(0.1)(ff)
        ff = Dense(d_model)(ff)
        x = LayerNormalization()(x + ff)
    x = GlobalAveragePooling1D()(x)
    out = Dense(n_out)(x)
    return Model(inp, out, name="iTransformer")


def _train_and_eval(build_fn, X_tr, y_tr, X_te, y_te_real, scaler_ts, epochs, batch_size, seed, learning_rate):
    """RevIN is applied to the model's input only, to counter non-stationary shift
    across windows. The target stays in the (already bounded, [0,1]-ish) MinMax
    scale rather than being re-normalized by each window's own per-sample std:
    many windows in this trace are near-constant (repeated identical job sizes),
    so a per-sample std collapses toward its epsilon floor and re-normalizing the
    target against it blows the loss up by orders of magnitude."""
    tf.random.set_seed(seed)
    mean_tr, std_tr = revin_fit(X_tr)
    X_tr_n = revin_normalize(X_tr, mean_tr, std_tr)

    mean_te_in, std_te_in = revin_fit(X_te)
    X_te_n = revin_normalize(X_te, mean_te_in, std_te_in)

    model = build_fn(X_tr.shape[1], X_tr.shape[2], y_tr.shape[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True)
    rlr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-7)
    hist = model.fit(
        X_tr_n, y_tr, epochs=epochs, batch_size=batch_size,
        validation_split=0.15, callbacks=[es, rlr], verbose=0,
    )
    pred_scaled = model.predict(X_te_n, verbose=0)
    pred_real = scaler_ts.inverse_transform(pred_scaled)
    mape = mape_per_dim(y_te_real, pred_real)
    return mape, pred_real, hist


def run(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    predicted_class_train: np.ndarray,
    predicted_class_test: np.ndarray,
    output_dir: Path = FIGURES_DIR,
    window_size: int = WINDOW_SIZE,
    seeds: list[int] = SEEDS,
    epochs: int = 80,
    batch_size: int = 128,
) -> dict[str, Any]:
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    predicted_class_full = np.concatenate([predicted_class_train, predicted_class_test]).reshape(-1, 1)

    scaler_ts = MinMaxScaler()
    scaler_ts.fit(train_df[RESOURCE_COLS].fillna(0))
    resource_scaled_full = scaler_ts.transform(full_df[RESOURCE_COLS].fillna(0))

    full_input = np.hstack([resource_scaled_full, predicted_class_full])
    X_seq, y_seq = make_sequences(full_input, resource_scaled_full, window_size)

    n_train_seq = max(len(train_df) - window_size, 0)
    X_tr, y_tr = X_seq[:n_train_seq], y_seq[:n_train_seq]
    X_te, y_te = X_seq[n_train_seq:], y_seq[n_train_seq:]
    y_te_real = scaler_ts.inverse_transform(y_te)

    lstm_mapes, itrans_mapes = [], []
    lstm_rdma_ape_all, itrans_rdma_ape_all = [], []
    lstm_pred_repr, itrans_pred_repr, hist_repr = None, None, None
    rdma_idx = RESOURCE_NAMES.index("RDMA")

    for seed in seeds:
        l_mape, l_pred, l_hist = _train_and_eval(
            build_lstm, X_tr, y_tr, X_te, y_te_real, scaler_ts, epochs, batch_size, seed, learning_rate=1e-3
        )
        i_mape, i_pred, i_hist = _train_and_eval(
            build_itransformer, X_tr, y_tr, X_te, y_te_real, scaler_ts, epochs, batch_size, seed, learning_rate=5e-4
        )
        lstm_mapes.append(l_mape)
        itrans_mapes.append(i_mape)

        l_ape = np.abs((y_te_real[:, rdma_idx] - l_pred[:, rdma_idx]) / (np.abs(y_te_real[:, rdma_idx]) + 1e-8)) * 100
        i_ape = np.abs((y_te_real[:, rdma_idx] - i_pred[:, rdma_idx]) / (np.abs(y_te_real[:, rdma_idx]) + 1e-8)) * 100
        lstm_rdma_ape_all.append(l_ape)
        itrans_rdma_ape_all.append(i_ape)

        if seed == seeds[0]:
            lstm_pred_repr, itrans_pred_repr, hist_repr = l_pred, i_pred, (l_hist, i_hist)

    lstm_mapes = np.array(lstm_mapes)
    itrans_mapes = np.array(itrans_mapes)
    lstm_mape_mean, lstm_mape_std = lstm_mapes.mean(axis=0), lstm_mapes.std(axis=0)
    itrans_mape_mean, itrans_mape_std = itrans_mapes.mean(axis=0), itrans_mapes.std(axis=0)

    lstm_all_ok = bool(np.all(lstm_mape_mean < MAPE_THRESHOLD))
    itrans_all_ok = bool(np.all(itrans_mape_mean < MAPE_THRESHOLD))

    # Two-tailed, per Chapter 3's Data Analysis Plan ("every test is evaluated two-tailed
    # ... remaining sensitive to a significant effect in either direction") - a one-sided
    # test assuming iTransformer wins would silently discard evidence of a significant
    # effect running the other way.
    lstm_rdma_pooled = np.concatenate(lstm_rdma_ape_all)
    itrans_rdma_pooled = np.concatenate(itrans_rdma_ape_all)
    w_stat, w_p = wilcoxon(lstm_rdma_pooled, itrans_rdma_pooled, alternative="two-sided")
    median_diff = float(np.median(lstm_rdma_pooled - itrans_rdma_pooled))
    wilcoxon_rdma_favors = "iTransformer" if median_diff > 0 else "LSTM"

    x = np.arange(len(RESOURCE_NAMES))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w / 2, lstm_mape_mean, w, yerr=lstm_mape_std, label="LSTM", color="#2196F3", capsize=3)
    b2 = ax.bar(x + w / 2, itrans_mape_mean, w, yerr=itrans_mape_std, label="iTransformer", color="#FF9800", capsize=3)
    ax.axhline(MAPE_THRESHOLD, color="red", linestyle="--", label=f"{MAPE_THRESHOLD:.0f}% Threshold")
    ax.set_xticks(x); ax.set_xticklabels(RESOURCE_NAMES)
    ax.set_xlabel("Resource Dimension"); ax.set_ylabel("MAPE (%)")
    ax.legend()
    ax.set_title(f"RQ2: MAPE per Resource Dimension (mean +/- std over {len(seeds)} seeds)")
    save_fig("rq2_mape_comparison.png", output_dir)

    plt.figure(figsize=(12, 4))
    n_plot = min(200, len(y_te_real))
    plt.plot(y_te_real[:n_plot, rdma_idx], label="Actual", color="black", lw=1.5)
    plt.plot(lstm_pred_repr[:n_plot, rdma_idx], label="LSTM", color="#2196F3", ls="--")
    plt.plot(itrans_pred_repr[:n_plot, rdma_idx], label="iTransformer", color="#FF9800", ls=":")
    plt.title("RQ2: RDMA Resource Demand Prediction Trace (seed 0)")
    plt.xlabel("Time Step"); plt.ylabel("RDMA Request"); plt.legend()
    save_fig("rq2_rdma_trace.png", output_dir)

    l_hist, i_hist = hist_repr
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(l_hist.history["loss"], label="Train"); axes[0].plot(l_hist.history["val_loss"], label="Val")
    axes[0].set_title("LSTM Training Loss (seed 0)"); axes[0].legend()
    axes[1].plot(i_hist.history["loss"], label="Train"); axes[1].plot(i_hist.history["val_loss"], label="Val")
    axes[1].set_title("iTransformer Training Loss (seed 0)"); axes[1].legend()
    save_fig("rq2_training_curves.png", output_dir)

    cpu_idx = RESOURCE_NAMES.index("CPU")
    predicted_cpu_demand_test = itrans_pred_repr[:, cpu_idx] if itrans_all_ok else lstm_pred_repr[:, cpu_idx]

    return {
        "results": {
            "lstm_mape_mean": lstm_mape_mean.tolist(),
            "lstm_mape_std": lstm_mape_std.tolist(),
            "itransformer_mape_mean": itrans_mape_mean.tolist(),
            "itransformer_mape_std": itrans_mape_std.tolist(),
            "lstm_all_under_threshold": lstm_all_ok,
            "itransformer_all_under_threshold": itrans_all_ok,
            "wilcoxon_rdma_stat": float(w_stat),
            "wilcoxon_rdma_p": float(w_p),
            "wilcoxon_rdma_significant": bool(w_p < 0.05),
            "wilcoxon_rdma_favors": wilcoxon_rdma_favors,
            "h2_rdma_supported": bool(w_p < 0.05 and wilcoxon_rdma_favors == "iTransformer"),
            "n_seeds": len(seeds),
        },
        "predicted_cpu_demand_test": predicted_cpu_demand_test,
    }
