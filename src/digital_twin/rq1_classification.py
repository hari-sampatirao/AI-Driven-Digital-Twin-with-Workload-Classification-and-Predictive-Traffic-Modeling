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
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, roc_auc_score, silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import FIGURES_DIR, RANDOM_SEED, RQ1_FEATURES
from .eda import save_fig

H1_F1_TARGET = 0.90
H0_F1_FLOOR = 0.50
SHAP_H1_FEATURES = {"gpu_request", "rdma_request", "gpu_cpu_ratio"}
CLASS_NAMES = ["CN (General Compute)", "HN (Heterogeneous GPU)"]


def run(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> dict[str, Any]:
    X_train = train_df[RQ1_FEATURES].fillna(0)
    y_train = train_df["workload_class"]
    X_test = test_df[RQ1_FEATURES].fillna(0)
    y_test = test_df["workload_class"]

    scaler_pca = StandardScaler()
    X_scaled = scaler_pca.fit_transform(X_train)
    pca = PCA(n_components=min(4, X_scaled.shape[1]), random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=2, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)
    sil_score = float(silhouette_score(X_pca, cluster_labels))
    cluster_role_agreement = float(max(
        (cluster_labels == y_train.values).mean(),
        (cluster_labels == 1 - y_train.values).mean(),
    ))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sc1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y_train, cmap="coolwarm", alpha=0.35, s=5)
    axes[0].set_title("PCA - True Role (CN/HN)")
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    plt.colorbar(sc1, ax=axes[0])
    sc2 = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap="viridis", alpha=0.35, s=5)
    axes[1].set_title(f"PCA - K-Means Clusters (silhouette={sil_score:.3f})")
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    plt.colorbar(sc2, ax=axes[1])
    save_fig("rq1_pca_projection.png", output_dir)

    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb_clf = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.1, reg_lambda=1.0,
        scale_pos_weight=scale_pos,
        random_state=RANDOM_SEED, eval_metric="logloss",
        verbosity=0,
    )
    xgb_clf.fit(X_train, y_train)

    y_pred = xgb_clf.predict(X_test)
    y_proba = xgb_clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    roc = roc_auc_score(y_test, y_proba) if y_test.nunique() > 1 else float("nan")
    majority_baseline_acc = float(y_test.value_counts(normalize=True).max())

    explainer = shap.TreeExplainer(xgb_clf)
    shap_values = explainer.shap_values(X_test)
    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": RQ1_FEATURES, "mean_abs_shap": mean_shap})
        .sort_values("mean_abs_shap", ascending=False)
    )
    top3 = shap_df.head(3)["feature"].tolist()
    shap_h1_met = any(f in top3 for f in SHAP_H1_FEATURES)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=shap_df, x="mean_abs_shap", y="feature", palette="viridis")
    plt.title("RQ1: Mean |SHAP| Value per Feature")
    plt.xlabel("Mean |SHAP|")
    save_fig("rq1_shap_bar.png", output_dir)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"RQ1: XGBoost Confusion Matrix (Macro F1={f1_mac:.3f})")
    plt.ylabel("True"); plt.xlabel("Predicted")
    save_fig("rq1_confusion_matrix.png", output_dir)

    predicted_class_train = xgb_clf.predict(X_train)
    predicted_class_test = y_pred

    return {
        "results": {
            "accuracy": float(acc),
            "macro_f1": float(f1_mac),
            "roc_auc": float(roc),
            "majority_baseline_accuracy": majority_baseline_acc,
            "silhouette_score": sil_score,
            "cluster_role_agreement": cluster_role_agreement,
            "confusion_matrix": cm.tolist(),
            "shap_ranking": shap_df.to_dict(orient="records"),
            "top3_shap_features": top3,
            "h0_rejected": bool(f1_mac > H0_F1_FLOOR),
            "h1_f1_met": bool(f1_mac > H1_F1_TARGET),
            "h1_shap_met": bool(shap_h1_met),
        },
        "model": xgb_clf,
        "predicted_class_train": predicted_class_train,
        "predicted_class_test": predicted_class_test,
    }
