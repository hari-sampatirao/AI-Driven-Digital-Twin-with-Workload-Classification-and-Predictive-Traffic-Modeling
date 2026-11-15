"""Layer 1 / RQ1: structural recoverability of the CN/HN role (Chapter 3, final).

Confirmatory test (H1): Delta_F1 = macroF1(XGBoost) - macroF1(majority-class reference)
on the 4,775 held-out instances, with a 95% paired moving-block-bootstrap percentile CI
(10,000 resamples, arrival order). H1(0) is rejected when the CI excludes zero; the
anticipated direction is supported only if it lies entirely above zero.

Supporting analyses (no separate test): the single-field rule (gpu_request > 0 -> HN),
a GPU-feature ablation, and a retrospective run adding run_time_minutes. The .90
benchmark is descriptive only.
"""
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, confusion_matrix, f1_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import bootstrap as bs
from .config import (
    CV_THRESHOLD, F1_BENCHMARK, FIGURES_DIR, N_BOOTSTRAP, RANDOM_SEED, RQ1_FEATURES,
    RQ1_GPU_FEATURES, RQ1_RETROSPECTIVE_FEATURE, SEEDS, SENSITIVITY_BLOCK_LENGTHS,
    SHAP_EXPECTED_DRIVERS,
)
from .eda import save_fig
from .stats_utils import summarize_replicates

CLASS_NAMES = ["CN (General Compute)", "HN (Heterogeneous GPU)"]


# --- macro F1 as a function of summed confusion counts -------------------------------

def confusion_columns(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-instance indicator columns [tp1, fp1, fn1, tp0]; summing them gives the
    confusion counts from which macro F1 is computed."""
    t, p = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return np.column_stack([(p == 1) & (t == 1), (p == 1) & (t == 0), (p == 0) & (t == 1), (p == 0) & (t == 0)]).astype(float)


def macro_f1_from_counts(c: np.ndarray) -> np.ndarray:
    """c: (B, 4) summed [tp1, fp1, fn1, tp0] -> (B,) macro F1 (zero_division = 0)."""
    tp1, fp1, fn1, tp0 = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    fp0, fn0 = fn1, fp1
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_1 = np.where(2 * tp1 + fp1 + fn1 > 0, 2 * tp1 / (2 * tp1 + fp1 + fn1), 0.0)
        f1_0 = np.where(2 * tp0 + fp0 + fn0 > 0, 2 * tp0 / (2 * tp0 + fp0 + fn0), 0.0)
    return (f1_0 + f1_1) / 2


def delta_f1_stat(c: np.ndarray) -> np.ndarray:
    """c: (B, 8) = [classifier counts | reference counts] -> (B,) Delta_F1."""
    return macro_f1_from_counts(c[:, :4]) - macro_f1_from_counts(c[:, 4:])


def paired_delta_f1(
    y_true: np.ndarray, pred_a: np.ndarray, pred_ref: np.ndarray, block_length: int,
    n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_SEED, clusters: np.ndarray | None = None,
) -> dict:
    cols = np.hstack([confusion_columns(y_true, pred_a), confusion_columns(y_true, pred_ref)])
    res = bs.bootstrap_ci(cols, delta_f1_stat, block_length, n_boot, seed, clusters)
    return {**res, **bs.ci_decision(res["ci_low"], res["ci_high"])}


# --- models ---------------------------------------------------------------------------

def build_xgb(scale_pos_weight: float, seed: int) -> XGBClassifier:
    """Fixed hyperparameters; Chapter 3 tunes none."""
    return XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight, random_state=seed, eval_metric="logloss", verbosity=0,
    )


def _fit_predict(train_df, test_df, features, seed):
    y_tr = train_df["workload_class"].to_numpy()
    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    model = build_xgb(spw, seed).fit(train_df[features], y_tr)
    return model, model.predict(test_df[features]), model.predict_proba(test_df[features])[:, 1]


def clustering_check(train_df: pd.DataFrame, features: list[str], seed: int = RANDOM_SEED) -> dict:
    """Unsupervised feature-space cross-check (PCA + 2-means). Validity evidence only:
    the features encode the label, so separation is not independent classification."""
    X = StandardScaler().fit_transform(train_df[features])
    X_pca = PCA(n_components=min(4, X.shape[1]), random_state=seed).fit_transform(X)
    labels = KMeans(n_clusters=2, random_state=seed, n_init=10).fit_predict(X_pca)
    y = train_df["workload_class"].to_numpy()
    n_sil = min(len(X_pca), 10_000)
    idx = np.random.default_rng(seed).choice(len(X_pca), n_sil, replace=False)
    return {
        "features": features,
        "silhouette": float(silhouette_score(X_pca[idx], labels[idx])) if len(set(labels)) > 1 else float("nan"),
        "adjusted_rand_index": float(adjusted_rand_score(y, labels)),
        "cluster_role_agreement": float(max((labels == y).mean(), (labels != y).mean())),
        "_X_pca": X_pca, "_labels": labels,
    }


def run(
    train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path = FIGURES_DIR,
    seeds: list[int] = SEEDS, n_boot: int = N_BOOTSTRAP,
) -> dict[str, Any]:
    y_train = train_df["workload_class"].to_numpy()
    y_test = test_df["workload_class"].to_numpy()

    # Primary seed: the frozen Layer 1 model used downstream and in the confirmatory test.
    model, y_pred, y_proba = _fit_predict(train_df, test_df, RQ1_FEATURES, RANDOM_SEED)
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    # Five-seed reproducibility (reported as mean, SD, CV; not used as N).
    seed_f1 = [macro_f1 if s == RANDOM_SEED else
               float(f1_score(y_test, _fit_predict(train_df, test_df, RQ1_FEATURES, s)[1], average="macro"))
               for s in seeds]

    # Majority-class reference: the training-majority rule applied to every instance.
    majority_class = int(np.bincount(y_train, minlength=2).argmax())
    y_majority = np.full_like(y_test, majority_class)
    majority_f1 = float(f1_score(y_test, y_majority, average="macro", zero_division=0))

    # Block length from the per-instance advantage over the majority rule.
    advantage = (y_pred == y_test).astype(float) - (y_majority == y_test).astype(float)
    blk = bs.block_length_rule([advantage])
    L = blk["block_length"]

    primary = paired_delta_f1(y_test, y_pred, y_majority, L, n_boot)

    # Sensitivity analyses: alternative block lengths, application clusters, instances.
    sensitivity = {f"block_{b}": paired_delta_f1(y_test, y_pred, y_majority, b, n_boot) for b in SENSITIVITY_BLOCK_LENGTHS}
    if "app_name" in test_df:
        sensitivity["application_cluster"] = paired_delta_f1(
            y_test, y_pred, y_majority, L, n_boot, clusters=test_df["app_name"].to_numpy())
    sensitivity["instance_level"] = paired_delta_f1(y_test, y_pred, y_majority, 1, n_boot)
    robust = all(s["h0_rejected"] == primary["h0_rejected"] and s["supported"] == primary["supported"]
                 for s in sensitivity.values())

    # Supporting analyses (descriptive; same bootstrap, no separate test).
    rule_pred = (test_df["gpu_request"].to_numpy() > 0).astype(int)
    single_field = {
        "rule": "gpu_request > 0 -> HN",
        "macro_f1": float(f1_score(y_test, rule_pred, average="macro")),
        "delta_vs_majority": paired_delta_f1(y_test, rule_pred, y_majority, L, n_boot),
        "agreement_with_xgboost": float((rule_pred == y_pred).mean()),
    }
    ablation_features = [f for f in RQ1_FEATURES if f not in RQ1_GPU_FEATURES]
    _, abl_pred, _ = _fit_predict(train_df, test_df, ablation_features, RANDOM_SEED)
    ablation = {
        "features": ablation_features,
        "macro_f1": float(f1_score(y_test, abl_pred, average="macro")),
        "delta_vs_majority": paired_delta_f1(y_test, abl_pred, y_majority, L, n_boot),
    }
    retro_features = RQ1_FEATURES + [RQ1_RETROSPECTIVE_FEATURE]
    _, retro_pred, _ = _fit_predict(train_df, test_df, retro_features, RANDOM_SEED)
    retrospective = {
        "features": retro_features,
        "macro_f1": float(f1_score(y_test, retro_pred, average="macro")),
        "delta_vs_majority": paired_delta_f1(y_test, retro_pred, y_majority, L, n_boot),
        "note": "run_time_minutes is a post-outcome field; retrospective only",
    }

    # Construct validity: clustering cross-check with and without the GPU-derived features.
    clus_all = clustering_check(train_df, RQ1_FEATURES)
    clus_nogpu = clustering_check(train_df, ablation_features)

    # SHAP attribution (convergent evidence).
    shap_values = shap.TreeExplainer(model).shap_values(test_df[RQ1_FEATURES])
    mean_shap = np.abs(np.asarray(shap_values)).mean(axis=0)
    shap_df = pd.DataFrame({"feature": RQ1_FEATURES, "mean_abs_shap": mean_shap}).sort_values("mean_abs_shap", ascending=False)
    top3 = shap_df.head(3)["feature"].tolist()
    total = float(shap_df["mean_abs_shap"].sum()) or 1.0
    expected_share = float(shap_df[shap_df["feature"].isin(SHAP_EXPECTED_DRIVERS)]["mean_abs_shap"].sum() / total)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    _plots(clus_all, clus_nogpu, train_df, shap_df, cm, macro_f1, output_dir)

    results = {
        "n_heldout": int(len(y_test)),
        "heldout_hn_share": float(y_test.mean()),
        "features": RQ1_FEATURES,
        "macro_f1": macro_f1,
        "accuracy": float((y_pred == y_test).mean()),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if len(set(y_test)) > 1 else float("nan"),
        "majority_class": majority_class,
        "majority_macro_f1": majority_f1,
        "block_length_rule": blk,
        "h1": {**primary, "test": "paired moving-block bootstrap, 95% percentile CI, two-tailed", "n_boot": n_boot},
        "h1_robust": bool(robust),
        "h1_sensitivity": sensitivity,
        "benchmark_090": {"value": F1_BENCHMARK, "exceeded": bool(macro_f1 > F1_BENCHMARK), "role": "descriptive only"},
        "single_field_rule": single_field,
        "gpu_feature_ablation": ablation,
        "retrospective_run_time": retrospective,
        "clustering_check": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                             for k, v in {"all_features": clus_all, "without_gpu_features": clus_nogpu}.items()},
        "shap_ranking": shap_df.to_dict(orient="records"),
        "top3_shap_features": top3,
        "shap_expected_drivers_share": expected_share,
        "shap_expected_drivers_are_top3": bool(set(top3) == set(SHAP_EXPECTED_DRIVERS)),
        "confusion_matrix": cm.tolist(),
        "seed_reproducibility": summarize_replicates(dict(zip(seeds, seed_f1)), CV_THRESHOLD),
    }
    return {
        "results": results,
        "model": model,
        "predicted_class_train": model.predict(train_df[RQ1_FEATURES]),
        "predicted_class_test": y_pred,
    }


def _plots(clus_all, clus_nogpu, train_df, shap_df, cm, macro_f1, output_dir):
    y = train_df["workload_class"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, c, title in [
        (axes[0], y, "PCA (8 features) - true role"),
        (axes[1], clus_all["_labels"], f"2-means, 8 features (sil={clus_all['silhouette']:.2f})"),
    ]:
        ax.scatter(clus_all["_X_pca"][:, 0], clus_all["_X_pca"][:, 1], c=c, cmap="coolwarm", alpha=0.35, s=5)
        ax.set_title(title); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    axes[2].scatter(clus_nogpu["_X_pca"][:, 0], clus_nogpu["_X_pca"][:, 1], c=y, cmap="coolwarm", alpha=0.35, s=5)
    axes[2].set_title(f"PCA without GPU features - true role (ARI of 2-means={clus_nogpu['adjusted_rand_index']:.2f})")
    axes[2].set_xlabel("PC1"); axes[2].set_ylabel("PC2")
    save_fig("rq1_pca_projection.png", output_dir)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=shap_df, x="mean_abs_shap", y="feature", color="#3b6ea5")
    plt.title("RQ1: Mean |SHAP| per feature (held-out)"); plt.xlabel("Mean |SHAP|")
    save_fig("rq1_shap_bar.png", output_dir)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"RQ1: XGBoost confusion matrix (macro F1={macro_f1:.3f})")
    plt.ylabel("True"); plt.xlabel("Predicted")
    save_fig("rq1_confusion_matrix.png", output_dir)
