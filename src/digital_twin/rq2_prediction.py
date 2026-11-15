"""Layer 2 / RQ2: LSTM and iTransformer forecasting skill (Chapter 3, final).

Each target is the *next* instance's five-dimensional request vector, predicted from a
12-step look-back over the arrival-ordered stream of all instances (the first 12
held-out targets use the last 12 training instances as context only). Input is the
class-enriched 6-dim vector: 5 MinMax-scaled resource fields + Layer 1's predicted class.

Primary metric: WAPE per dimension in original units, against the persistence
reference (next request = previous request).
  H2a-1: Delta(m,d) = WAPE(m,d) - WAPE(persistence,d) < 0 for all 10 model x dimension
         pairs; each pair succeeds when the upper bound of its two-sided 95% moving-block
         bootstrap CI is below 0 (intersection-union, no partial success).
  H2a-2: Delta_RDMA = WAPE(LSTM,RDMA) - WAPE(iTransformer,RDMA); two-tailed CI rule,
         positive (iTransformer lower) anticipated.
Wilcoxon tests on non-overlapping windows (strides 13, 26, 52) are sensitivity analyses.
Confirmatory tests use the primary seed; five seeds give reproducibility (mean/SD/CV).
"""
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew, wilcoxon

from . import bootstrap as bs
from .config import (
    CV_THRESHOLD, FIGURES_DIR, MAPE_BENCHMARK, N_BOOTSTRAP, RANDOM_SEED, RESOURCE_COLS,
    RESOURCE_NAMES, SEEDS, SENSITIVITY_BLOCK_LENGTHS, VALIDATION_TAIL_FRACTION,
    WILCOXON_STRIDES, WINDOW_SIZE,
)
from .data import fit_minmax
from .eda import save_fig
from .stats_utils import summarize_replicates

MODELS = ["LSTM", "iTransformer"]
RDMA = RESOURCE_NAMES.index("RDMA")
GPU = RESOURCE_NAMES.index("GPU")


# --- sequences and metrics ------------------------------------------------------------

def make_sequences(data: np.ndarray, target: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """X[i] = data[i : i+window], y[i] = target[i+window] (the next instance)."""
    idx = np.arange(window, len(data))
    X = np.stack([data[i - window:i] for i in idx]) if len(idx) else np.empty((0, window, data.shape[1]))
    return X, target[idx]


def wape(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-dimension WAPE (%) = sum|y - yhat| / sum|y| x 100 (Kolassa & Schutz, 2007)."""
    return np.abs(actual - pred).sum(axis=0) / np.abs(actual).sum(axis=0) * 100


def mape_nonzero(actual: np.ndarray, pred: np.ndarray, undefined_dims: tuple[int, ...] = (GPU,)) -> list:
    """Descriptive MAPE (%) averaged over non-zero actuals. GPU is reported as undefined:
    its request is zero for every CN instance."""
    out = []
    for d in range(actual.shape[1]):
        mask = actual[:, d] != 0
        if d in undefined_dims or not mask.any():
            out.append(None)
        else:
            out.append(float(np.mean(np.abs(actual[mask, d] - pred[mask, d]) / np.abs(actual[mask, d])) * 100))
    return out


def error_metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    e = actual - pred
    return {
        "wape": wape(actual, pred).tolist(),
        "mape": mape_nonzero(actual, pred),
        "mae": np.abs(e).mean(axis=0).tolist(),
        "rmse": np.sqrt((e ** 2).mean(axis=0)).tolist(),
    }


def wape_diff_stat(c: np.ndarray) -> np.ndarray:
    """c: (B, 3) summed [|e_a|, |e_b|, |y|] -> (WAPE_a - WAPE_b) in percentage points."""
    return (c[:, 0] - c[:, 1]) / c[:, 2] * 100


def wape_diff_ci(actual, pred_a, pred_b, block_length, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED) -> dict:
    cols = np.column_stack([np.abs(actual - pred_a), np.abs(actual - pred_b), np.abs(actual)])
    return bs.bootstrap_ci(cols, wape_diff_stat, block_length, n_boot, seed)


# --- models -----------------------------------------------------------------------------

def _wrap_revin(backbone_fn, window: int, n_in: int, n_out: int, name: str):
    import keras
    from .revin import keras_layers
    RevINNormalize, RevINDenormalize = keras_layers()
    inp = keras.Input(shape=(window, n_in))
    x_n, mean, std = RevINNormalize(n_norm=n_out)(inp)
    out = backbone_fn(x_n)
    return keras.Model(inp, RevINDenormalize()([out, mean, std]), name=name)


def build_lstm(window: int, n_in: int, n_out: int):
    """Stacked LSTM: 128/64 hidden units, 20% dropout."""
    from keras import layers

    def backbone(x):
        x = layers.LSTM(128, return_sequences=True)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(64)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(32, activation="relu")(x)
        return layers.Dense(n_out)(x)
    return _wrap_revin(backbone, window, n_in, n_out, "LSTM")


def build_itransformer(window: int, n_in: int, n_out: int, d_model: int = 128, n_heads: int = 4,
                       ff_dim: int = 256, n_layers: int = 2, dropout: float = 0.1):
    """iTransformer (Liu et al., 2024): each variate's whole look-back window is one token
    (variate-token embedding), attention runs across variates; 2 layers, 4 heads,
    width 128, feed-forward 256, dropout 0.1, average pooling."""
    from keras import layers

    def backbone(x):
        x = layers.Permute((2, 1))(x)                 # (batch, variates, window)
        x = layers.Dense(d_model)(x)                  # variate tokens
        for _ in range(n_layers):
            attn = layers.MultiHeadAttention(num_heads=n_heads, key_dim=d_model // n_heads, dropout=dropout)(x, x)
            x = layers.LayerNormalization()(x + attn)
            ff = layers.Dense(ff_dim, activation="gelu")(x)
            ff = layers.Dropout(dropout)(ff)
            x = layers.LayerNormalization()(x + layers.Dense(d_model)(ff))
        x = layers.GlobalAveragePooling1D()(x)
        return layers.Dense(n_out)(x)
    return _wrap_revin(backbone, window, n_in, n_out, "iTransformer")


BUILDERS = {"LSTM": (build_lstm, 1e-3), "iTransformer": (build_itransformer, 5e-4)}


def _train_predict(name, X_fit, y_fit, X_val, y_val, X_te, epochs, batch_size, seed):
    import keras
    keras.utils.set_random_seed(seed)
    build, lr = BUILDERS[name]
    model = build(X_fit.shape[1], X_fit.shape[2], y_fit.shape[1])
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mae")      # L1 matches WAPE
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-7),
    ]
    hist = model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=epochs,
                     batch_size=batch_size, callbacks=cbs, verbose=0)
    return model.predict(X_val, verbose=0), model.predict(X_te, verbose=0), hist.history


# --- main --------------------------------------------------------------------------------

def build_tensors(train_df, test_df, predicted_class_train, predicted_class_test, window_size=WINDOW_SIZE,
                  val_fraction=VALIDATION_TAIL_FRACTION) -> dict:
    scaler = fit_minmax(train_df)
    stream = pd.concat([train_df, test_df], ignore_index=True)
    res_scaled = scaler.transform(stream[RESOURCE_COLS].to_numpy(dtype=float))
    cls = np.concatenate([predicted_class_train, predicted_class_test]).astype(float).reshape(-1, 1)
    X, y = make_sequences(np.hstack([res_scaled, cls]), res_scaled, window_size)

    n_train_seq = len(train_df) - window_size
    n_fit = int(round(n_train_seq * (1 - val_fraction)))
    raw = stream[RESOURCE_COLS].to_numpy(dtype=float)
    return {
        "scaler": scaler,
        "X_fit": X[:n_fit], "y_fit": y[:n_fit],
        "X_val": X[n_fit:n_train_seq], "y_val": y[n_fit:n_train_seq],
        "X_te": X[n_train_seq:],
        "y_val_real": raw[window_size + n_fit:len(train_df)],
        "y_te_real": raw[len(train_df):],
        # Persistence: next request = the previous instance's request.
        "persist_val": raw[window_size + n_fit - 1:len(train_df) - 1],
        "persist_te": raw[len(train_df) - 1:-1],
        "n_fit": n_fit, "n_val": n_train_seq - n_fit,
    }


def run(
    train_df: pd.DataFrame, test_df: pd.DataFrame,
    predicted_class_train: np.ndarray, predicted_class_test: np.ndarray,
    output_dir: Path = FIGURES_DIR, window_size: int = WINDOW_SIZE, seeds: list[int] = SEEDS,
    epochs: int = 80, batch_size: int = 128, n_boot: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    t = build_tensors(train_df, test_df, predicted_class_train, predicted_class_test, window_size)
    inv = t["scaler"].inverse_transform
    y_te, y_val = t["y_te_real"], t["y_val_real"]
    primary_seed = RANDOM_SEED if RANDOM_SEED in seeds else seeds[0]

    preds_te = {m: {} for m in MODELS}
    preds_val = {m: {} for m in MODELS}
    histories = {}
    for seed in seeds:
        for m in MODELS:
            pv, pt, h = _train_predict(m, t["X_fit"], t["y_fit"], t["X_val"], t["y_val"], t["X_te"],
                                       epochs, batch_size, seed)
            preds_val[m][seed], preds_te[m][seed] = inv(pv), inv(pt)
            if seed == primary_seed:
                histories[m] = h

    persistence = t["persist_te"]
    metrics = {"persistence": error_metrics(y_te, persistence)}
    for m in MODELS:
        metrics[m] = error_metrics(y_te, preds_te[m][primary_seed])

    # Seed reproducibility of per-dimension WAPE.
    reproducibility = {
        m: {RESOURCE_NAMES[d]: summarize_replicates({s: wape(y_te, preds_te[m][s])[d] for s in seeds}, CV_THRESHOLD)
            for d in range(len(RESOURCE_NAMES))}
        for m in MODELS
    }

    # Block length: max over the ten |e_m| - |e_p| series and the LSTM - iTransformer RDMA series.
    p_l, p_i = preds_te["LSTM"][primary_seed], preds_te["iTransformer"][primary_seed]
    loss_diffs = [np.abs(y_te[:, d] - preds_te[m][primary_seed][:, d]) - np.abs(y_te[:, d] - persistence[:, d])
                  for m in MODELS for d in range(len(RESOURCE_NAMES))]
    loss_diffs.append(np.abs(y_te[:, RDMA] - p_l[:, RDMA]) - np.abs(y_te[:, RDMA] - p_i[:, RDMA]))
    blk = bs.block_length_rule(loss_diffs)

    def h2a1_at(L):
        pairs = {}
        for m in MODELS:
            for d, dim in enumerate(RESOURCE_NAMES):
                ci = wape_diff_ci(y_te[:, d], preds_te[m][primary_seed][:, d], persistence[:, d], L, n_boot)
                w_m, w_p = metrics[m]["wape"][d], metrics["persistence"]["wape"][d]
                pairs[f"{m}/{dim}"] = {**ci, "success": bool(ci["ci_high"] < 0),
                                       "skill": float(1 - w_m / w_p) if w_p > 0 else None}
        return {"pairs": pairs, "supported": all(p["success"] for p in pairs.values()),
                "n_success": sum(p["success"] for p in pairs.values())}

    def h2a2_at(L):
        ci = wape_diff_ci(y_te[:, RDMA], p_l[:, RDMA], p_i[:, RDMA], L, n_boot)
        w_l, w_i = metrics["LSTM"]["wape"][RDMA], metrics["iTransformer"]["wape"][RDMA]
        return {**ci, **bs.ci_decision(ci["ci_low"], ci["ci_high"]),
                "effect_size": float(1 - w_i / w_l) if w_l > 0 else None}

    L = blk["block_length"]
    h2a1, h2a2 = h2a1_at(L), h2a2_at(L)
    rob1 = {f"block_{b}": h2a1_at(b) for b in SENSITIVITY_BLOCK_LENGTHS}
    rob2 = {f"block_{b}": h2a2_at(b) for b in SENSITIVITY_BLOCK_LENGTHS}
    h2a1["robust"] = all(r["supported"] == h2a1["supported"] for r in rob1.values())
    h2a2["robust"] = all(r["h0_rejected"] == h2a2["h0_rejected"] and r["supported"] == h2a2["supported"]
                         for r in rob2.values())

    # Layer 3 forecaster: lower dimension-averaged WAPE on the validation tail, primary seed.
    val_wape = {m: float(np.mean(wape(y_val, preds_val[m][primary_seed]))) for m in MODELS}
    chosen = min(val_wape, key=val_wape.get)

    _plots(y_te, persistence, preds_te, primary_seed, metrics, reproducibility, histories, output_dir)

    results = {
        "n_sequences": int(len(y_te)), "n_fit": t["n_fit"], "n_validation_tail": t["n_val"],
        "primary_seed": primary_seed, "n_seeds": len(seeds), "dimensions": RESOURCE_NAMES,
        "metrics_primary_seed": metrics,
        "block_length_rule": blk,
        "h2a1": h2a1, "h2a1_robustness": rob1,
        "h2a2": h2a2, "h2a2_robustness": rob2,
        "wilcoxon_sensitivity": wilcoxon_sensitivity(y_te[:, RDMA], p_l[:, RDMA], p_i[:, RDMA]),
        "mape_benchmark": {
            "value": MAPE_BENCHMARK, "role": "descriptive only",
            **{m: {RESOURCE_NAMES[d]: (None if v is None else bool(v < MAPE_BENCHMARK))
                   for d, v in enumerate(metrics[m]["mape"])} for m in MODELS},
        },
        "seed_reproducibility_wape": reproducibility,
        "validation_tail_wape": val_wape,
        "layer3_forecaster": chosen,
    }
    return {
        "results": results,
        "forecast_test": np.clip(preds_te[chosen][primary_seed], 0, None),
        "forecasts_by_model": {m: preds_te[m][primary_seed] for m in MODELS},
        "persistence_test": persistence,
        "actual_test": y_te,
    }


def wilcoxon_sensitivity(actual, pred_lstm, pred_itrans, strides=WILCOXON_STRIDES) -> dict:
    """Two-tailed Wilcoxon signed-rank on paired RDMA absolute-percentage-error
    differences (LSTM - iTransformer) over non-overlapping windows, for every offset.
    Ljung-Box is a diagnostic only; skewness is reported because Wilcoxon reads as a
    location difference only under rough symmetry."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    mask = actual != 0
    diff = np.full(len(actual), np.nan)
    diff[mask] = (np.abs(actual[mask] - pred_lstm[mask]) - np.abs(actual[mask] - pred_itrans[mask])) / np.abs(actual[mask]) * 100
    out = {}
    for s in strides:
        ps, ns, sk, lb, meds = [], [], [], [], []
        for off in range(s):
            d = diff[off::s]
            d = d[np.isfinite(d)]
            ns.append(len(d))
            nz = d[d != 0]
            if len(nz) < 10:
                continue
            ps.append(float(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue))
            sk.append(float(skew(d)))
            meds.append(float(np.median(d)))
            lags = max(1, min(10, len(d) // 5))
            lb.append(float(acorr_ljungbox(d, lags=[lags])["lb_pvalue"].iloc[0]))
        out[f"stride_{s}"] = {
            "n_offsets": s, "n_per_offset": [min(ns), max(ns)],
            "median_p": float(np.median(ps)) if ps else None,
            "share_p_below_05": float(np.mean(np.array(ps) < 0.05)) if ps else None,
            "median_of_median_diff": float(np.median(meds)) if meds else None,
            "median_skewness": float(np.median(sk)) if sk else None,
            "median_ljung_box_p": float(np.median(lb)) if lb else None,
        }
    return out


def _plots(y_te, persistence, preds_te, primary_seed, metrics, repro, histories, output_dir):
    x = np.arange(len(RESOURCE_NAMES))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, metrics["persistence"]["wape"], w, label="Persistence", color="#9e9e9e")
    for k, (m, col) in enumerate([("LSTM", "#2b6cb0"), ("iTransformer", "#dd6b20")]):
        means = [repro[m][d]["mean"] for d in RESOURCE_NAMES]
        sds = [repro[m][d]["sd"] for d in RESOURCE_NAMES]
        ax.bar(x + k * w, means, w, yerr=sds, capsize=3, label=m, color=col)
    ax.set_xticks(x); ax.set_xticklabels(RESOURCE_NAMES)
    ax.set_ylabel("WAPE (%)"); ax.legend()
    ax.set_title("RQ2: WAPE per dimension vs persistence (models: mean +/- SD over seeds)")
    save_fig("rq2_wape_comparison.png", output_dir)

    n = min(200, len(y_te))
    plt.figure(figsize=(12, 4))
    plt.plot(y_te[:n, RDMA], label="Actual", color="black", lw=1.5)
    plt.plot(persistence[:n, RDMA], label="Persistence", color="#9e9e9e", lw=1)
    plt.plot(preds_te["LSTM"][primary_seed][:n, RDMA], label="LSTM", color="#2b6cb0", ls="--")
    plt.plot(preds_te["iTransformer"][primary_seed][:n, RDMA], label="iTransformer", color="#dd6b20", ls=":")
    plt.title(f"RQ2: RDMA next-instance forecast, first {n} held-out targets (seed {primary_seed})")
    plt.xlabel("Held-out sequence"); plt.ylabel("rdma_request"); plt.legend()
    save_fig("rq2_rdma_trace.png", output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, m in zip(axes, MODELS):
        ax.plot(histories[m]["loss"], label="Train (fit portion)")
        ax.plot(histories[m]["val_loss"], label="Validation tail")
        ax.set_title(f"{m} L1 loss (seed {primary_seed})"); ax.legend()
    save_fig("rq2_training_curves.png", output_dir)
