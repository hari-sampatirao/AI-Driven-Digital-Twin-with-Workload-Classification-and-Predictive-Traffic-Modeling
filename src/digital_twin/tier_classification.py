"""Three-tier classification framework from project_final.ipynb / final_project_report.pdf,
re-implemented on top of this project's data pipeline (time-zero imputation, chronological
split) with three corrections to the original notebook:

1. Made genuinely hierarchical. The report's own abstract describes this as a
   "three-tier architecture" (Tier 1 -> Tier 2 -> Tier 3), but the notebook actually ran
   Tier 2 and Tier 3's K-Means clustering on the FULL dataset independently of Tier 1's
   output - lifecycle phases (Training/Inference/...) and AI-paradigm categories
   (Generative/Agentic/...) were clustered using batch/online jobs mixed in, even though
   those concepts only make sense for AI workloads. Here, Tier 2 clusters only within
   Tier 1's ai/ai-long subset, and Tier 3 assigns "Non AI" deterministically to Tier 1's
   batch/online rows and clusters only the ai/ai-long subset into the remaining
   AI-paradigm categories.
2. Tier 1's classifiers now train with class-imbalance weighting (`sample_weight` for
   XGBoost, `class_weight="balanced"` for RandomForest) instead of unweighted fitting
   against a 71%-majority class distribution, which is why the original scored
   near-perfect on batch/online but F1 ~0.36-0.42 on the ai/ai-long minority classes.
3. Tier 3 fit K-Means/silhouette on UNSCALED features (project_final.ipynb cells 111-114
   compute `X_scaled` but then run the k-selection loop and the final fit on the
   unscaled `X`), which trivially inflates separation because memory_request/
   disk_request dominate by raw magnitude. Here both the k-selection curve and the
   final fit always use the same standardized feature matrix.

Both Tier 2 and Tier 3 also replace the original's manual "eyeball the centroid table"
cluster-to-label dictionary with a reproducible nearest-archetype assignment: each
archetype is built from data-driven percentile anchors computed WITHIN the relevant
subset (not invented numbers, not global-population percentiles that dilute the signal
with irrelevant rows), and each cluster centroid is assigned to whichever archetype it
is closest to in standardized space, with the distance margin reported so ambiguous
assignments are visible rather than silently accepted.
"""
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import RANDOM_SEED
from .eda import save_fig

TIER1_BASIC_FEATURES = ["cpu_request", "memory_request", "gpu_request", "rdma_request", "disk_request"]
AI_JOB_TYPES = ("ai", "ai-long")

TIER2_FEATURES = [
    "cpu_request", "gpu_request", "memory_request", "disk_request", "rdma_request",
    "run_time_hours", "cpu_memory_ratio", "gpu_cpu_ratio", "memory_disk_ratio",
]
TIER2_ARCHETYPES = {
    # domain rubric from project_final.ipynb cell 89, expressed as percentile anchors
    # computed within the ai/ai-long subset (see run_tier2), not invented numbers.
    "Training":      {"gpu_request": "p90", "cpu_request": "p50", "memory_request": "p90",
                       "disk_request": "p50", "rdma_request": "p90", "run_time_hours": "p90",
                       "cpu_memory_ratio": "p50", "gpu_cpu_ratio": "p90", "memory_disk_ratio": "p50"},
    "Inference":     {"gpu_request": "p90", "cpu_request": "p10", "memory_request": "p10",
                       "disk_request": "p10", "rdma_request": "p50", "run_time_hours": "p10",
                       "cpu_memory_ratio": "p50", "gpu_cpu_ratio": "p50", "memory_disk_ratio": "p10"},
    "Tuning":        {"gpu_request": "p90", "cpu_request": "p50", "memory_request": "p50",
                       "disk_request": "p50", "rdma_request": "p50", "run_time_hours": "p50",
                       "cpu_memory_ratio": "p50", "gpu_cpu_ratio": "p50", "memory_disk_ratio": "p50"},
    "Preprocessing": {"gpu_request": "p10", "cpu_request": "p90", "memory_request": "p90",
                       "disk_request": "p90", "rdma_request": "p10", "run_time_hours": "p50",
                       "cpu_memory_ratio": "p90", "gpu_cpu_ratio": "p10", "memory_disk_ratio": "p90"},
    "Deployment":    {"gpu_request": "p10", "cpu_request": "p10", "memory_request": "p10",
                       "disk_request": "p10", "rdma_request": "p10", "run_time_hours": "p10",
                       "cpu_memory_ratio": "p10", "gpu_cpu_ratio": "p10", "memory_disk_ratio": "p10"},
}

TIER3_FEATURES = [
    "cpu_request", "gpu_request", "memory_request", "disk_request",
    "cpu_gpu_ratio", "comm_intensity", "memory_cpu_ratio", "rdma_ratio", "disk_ratio",
]
# Speculative: even conditioned on Tier 1's ai/ai-long subset (so all rows here already
# have gpu_request>0), the Alibaba trace still has no feature that distinguishes
# generative / agentic / deep-learning / traditional-ML paradigms (no token counts,
# tool-call telemetry, or model-architecture signal). These differentiate only on
# communication pattern (comm_intensity/rdma_ratio) and disk footprint - see
# run_tier3()'s "label_validity_warning".
TIER3_AI_ARCHETYPES = {
    "Deep Learning":  {"cpu_gpu_ratio": "p50", "comm_intensity": "p50", "memory_cpu_ratio": "p90",
                        "rdma_ratio": "p50", "disk_ratio": "p50"},
    "Generative":     {"cpu_gpu_ratio": "p10", "comm_intensity": "p90", "memory_cpu_ratio": "p50",
                        "rdma_ratio": "p90", "disk_ratio": "p10"},
    "Agentic":        {"cpu_gpu_ratio": "p10", "comm_intensity": "p90", "memory_cpu_ratio": "p50",
                        "rdma_ratio": "p50", "disk_ratio": "p90"},
    "Traditional ML": {"cpu_gpu_ratio": "p90", "comm_intensity": "p10", "memory_cpu_ratio": "p10",
                        "rdma_ratio": "p10", "disk_ratio": "p50"},
}
TIER3_AI_FEATURES = ["cpu_gpu_ratio", "comm_intensity", "memory_cpu_ratio", "rdma_ratio", "disk_ratio"]


def _percentile_anchors(df: pd.DataFrame, features: list[str]) -> dict[str, dict[str, float]]:
    anchors = {}
    for f in features:
        anchors[f] = {
            "p10": float(df[f].quantile(0.10)),
            "p50": float(df[f].quantile(0.50)),
            "p90": float(df[f].quantile(0.90)),
        }
    return anchors


def _archetype_matrix(archetypes: dict[str, dict[str, str]], anchors: dict[str, dict[str, float]], features: list[str]) -> pd.DataFrame:
    rows = {}
    for name, spec in archetypes.items():
        rows[name] = [anchors[f][spec[f]] for f in features]
    return pd.DataFrame(rows, index=features).T


def _assign_nearest_archetype(
    cluster_centroids_scaled: np.ndarray, archetype_df: pd.DataFrame, scaler: StandardScaler, features: list[str],
) -> tuple[list[str], list[float], list[float]]:
    archetype_scaled = scaler.transform(archetype_df[features])
    names = list(archetype_df.index)
    labels, margins, distances = [], [], []
    for centroid in cluster_centroids_scaled:
        dists = np.linalg.norm(archetype_scaled - centroid, axis=1)
        order = np.argsort(dists)
        labels.append(names[order[0]])
        distances.append(float(dists[order[0]]))
        margins.append(float((dists[order[1]] - dists[order[0]]) / (dists[order[0]] + 1e-9)) if len(order) > 1 else float("inf"))
    return labels, distances, margins


def rule_based_job_type(df: pd.DataFrame) -> pd.Series:
    def classify(row):
        if row["gpu_request"] > 0:
            return "ai-long" if row["run_time_hours"] > 24 else "ai"
        elif row["cpu_request"] >= 32 and row["memory_request"] >= 200:
            return "batch"
        elif row["cpu_request"] < 32 and row["memory_request"] < 200:
            return "online"
        return "batch"
    return df.apply(classify, axis=1)


def _with_job_type_rule(df: pd.DataFrame) -> pd.DataFrame:
    if "job_type_rule" in df.columns:
        return df
    df = df.copy()
    df["job_type_rule"] = rule_based_job_type(df)
    return df


def run_tier1(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    train_df = _with_job_type_rule(train_df)
    test_df = _with_job_type_rule(test_df)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["job_type_rule"])
    y_test = le.transform(test_df["job_type_rule"])
    X_train = train_df[TIER1_BASIC_FEATURES].fillna(0)
    X_test = test_df[TIER1_BASIC_FEATURES].fillna(0)

    rf = RandomForestClassifier(
        n_estimators=100, max_depth=8, min_samples_split=20, min_samples_leaf=10,
        max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_f1 = f1_score(y_test, rf_pred, average="macro")

    train_weights = compute_sample_weight("balanced", y_train)
    xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        random_state=RANDOM_SEED, eval_metric="mlogloss", verbosity=0,
    )
    xgb.fit(X_train, y_train, sample_weight=train_weights)
    xgb_pred = xgb.predict(X_test)
    xgb_f1 = f1_score(y_test, xgb_pred, average="macro")
    xgb_per_class_f1 = f1_score(y_test, xgb_pred, average=None)

    majority_baseline = float(pd.Series(y_test).value_counts(normalize=True).max())

    best_pred, best_name = (xgb_pred, "XGBoost") if xgb_f1 >= rf_f1 else (rf_pred, "RandomForest")
    best_per_class_f1 = f1_score(y_test, best_pred, average=None)
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Tier 1: {best_name} Confusion Matrix (job_type_rule, class-weighted)")
    plt.ylabel("True"); plt.xlabel("Predicted")
    save_fig("tier1_confusion_matrix.png", output_dir)

    feat_imp = pd.Series(xgb.feature_importances_, index=TIER1_BASIC_FEATURES).sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=feat_imp.values, y=feat_imp.index)
    plt.title("Tier 1: XGBoost Feature Importance")
    save_fig("tier1_feature_importance.png", output_dir)

    return {
        "classes": list(le.classes_),
        "class_distribution_train": train_df["job_type_rule"].value_counts().to_dict(),
        "class_distribution_test": test_df["job_type_rule"].value_counts().to_dict(),
        "majority_baseline_accuracy": majority_baseline,
        "random_forest_macro_f1": float(rf_f1),
        "xgboost_macro_f1": float(xgb_f1),
        "xgboost_per_class_f1": dict(zip(le.classes_, xgb_per_class_f1.tolist())),
        "best_model": best_name,
        "best_model_per_class_f1": dict(zip(le.classes_, best_per_class_f1.tolist())),
        "feature_importance": feat_imp.to_dict(),
        "confusion_matrix": cm.tolist(),
    }


def run_tier2(df: pd.DataFrame, output_dir: Path, optimal_k_override: int | None = None, k_range: range = range(2, 15)) -> dict[str, Any]:
    """Clusters only within Tier 1's ai/ai-long subset - lifecycle phases
    (Training/Inference/Preprocessing/Tuning/Deployment) are an AI-workload concept and
    are meaningless for a plain CPU batch/online job, so mixing those in (as the
    original notebook did, clustering the full population) only dilutes the signal."""
    df_full = _with_job_type_rule(df)
    df_ai = df_full[df_full["job_type_rule"].isin(AI_JOB_TYPES)].copy()

    X = df_ai[TIER2_FEATURES].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    silhouettes = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        silhouettes[k] = float(silhouette_score(X_scaled, labels))
    best_k_by_silhouette = max(silhouettes, key=silhouettes.get)

    plt.figure(figsize=(8, 5))
    plt.plot(list(silhouettes.keys()), list(silhouettes.values()), marker="o")
    plt.axvline(best_k_by_silhouette, color="green", linestyle="--", label=f"best silhouette k={best_k_by_silhouette}")
    if optimal_k_override:
        plt.axvline(optimal_k_override, color="red", linestyle=":", label=f"override k={optimal_k_override}")
    plt.xlabel("Number of clusters"); plt.ylabel("Silhouette score")
    plt.title("Tier 2: Silhouette Score vs k (ai/ai-long subset, standardized)")
    plt.legend()
    save_fig("tier2_silhouette_curve.png", output_dir)

    k = optimal_k_override or best_k_by_silhouette
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    sil_at_k = float(silhouette_score(X_scaled, cluster_labels))

    anchors = _percentile_anchors(df_ai, TIER2_FEATURES)
    archetype_df = _archetype_matrix(TIER2_ARCHETYPES, anchors, TIER2_FEATURES)
    names, distances, margins = _assign_nearest_archetype(kmeans.cluster_centers_, archetype_df, scaler, TIER2_FEATURES)
    cluster_to_label = dict(enumerate(names))
    ambiguous_clusters = [c for c, m in enumerate(margins) if m < 0.10]

    df_ai["cluster"] = cluster_labels
    df_ai["life_cycle_classification"] = df_ai["cluster"].map(cluster_to_label)
    centroid_profile = df_ai.groupby("life_cycle_classification")[TIER2_FEATURES].mean().round(2)

    plt.figure(figsize=(10, 6))
    sns.countplot(x="life_cycle_classification", data=df_ai, order=df_ai["life_cycle_classification"].value_counts().index)
    plt.title(f"Tier 2: Lifecycle Classification, ai/ai-long subset (k={k}, silhouette={sil_at_k:.3f})")
    plt.xticks(rotation=30)
    save_fig("tier2_lifecycle_distribution.png", output_dir)

    le = LabelEncoder()
    y = le.fit_transform(df_ai["life_cycle_classification"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, random_state=RANDOM_SEED, eval_metric="mlogloss", verbosity=0,
    )
    xgb.fit(X_train, y_train)
    macro_f1 = float(f1_score(y_test, xgb.predict(X_test), average="macro"))

    return {
        "n_ai_subset_rows": int(len(df_ai)),
        "silhouette_by_k": silhouettes,
        "best_k_by_silhouette": best_k_by_silhouette,
        "k_used": k,
        "silhouette_at_k_used": sil_at_k,
        "cluster_to_label": cluster_to_label,
        "archetype_assignment_distance": dict(enumerate(distances)),
        "archetype_assignment_margin": dict(enumerate(margins)),
        "ambiguous_clusters": ambiguous_clusters,
        "centroid_profile": centroid_profile.to_dict(orient="index"),
        "class_distribution": df_ai["life_cycle_classification"].value_counts().to_dict(),
        "xgboost_macro_f1_on_pseudo_labels": macro_f1,
        "quality_assessment": (
            f"k={k} on the ai/ai-long subset ({len(df_ai)} rows) gives silhouette={sil_at_k:.3f} "
            f"(best achievable across k=2..{max(k_range)} is k={best_k_by_silhouette} at "
            f"{silhouettes[best_k_by_silhouette]:.3f}). "
            + ("No ambiguous archetype assignments." if not ambiguous_clusters else
               f"Clusters {ambiguous_clusters} are within 10% distance of their second-nearest archetype - "
               "borderline assignments, worth inspecting the centroid_profile table directly.")
        ),
        "instance_labels": df_ai["life_cycle_classification"],
    }


def run_tier3(df: pd.DataFrame, output_dir: Path, k_range: range = range(2, 9), use_speculative_labels: bool = True) -> dict[str, Any]:
    """Tier 1's batch/online rows are assigned "Non AI" deterministically (no clustering
    needed - Tier 1 already established these aren't AI workloads). Only the ai/ai-long
    subset is clustered into the remaining AI-paradigm categories, differentiated on
    communication pattern and disk footprint since all rows here already have
    gpu_request>0 by construction."""
    df_full = _with_job_type_rule(df)
    non_ai_mask = ~df_full["job_type_rule"].isin(AI_JOB_TYPES)
    df_ai = df_full[~non_ai_mask].copy()

    X = df_ai[TIER3_AI_FEATURES].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    silhouettes_scaled = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        silhouettes_scaled[k] = float(silhouette_score(X_scaled, labels))
    best_k = max(silhouettes_scaled, key=silhouettes_scaled.get)

    # Same ai/ai-long subset as the scaled run above (hierarchy fix applies either way) -
    # this replicates the ORIGINAL notebook's scaling bug specifically: unscaled features,
    # and its full 9-feature set rather than the 5 differentiating features used above.
    X_ai_unscaled_orig_features = df_ai[TIER3_FEATURES].fillna(0)
    silhouettes_unscaled = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_ai_unscaled_orig_features.values)
        silhouettes_unscaled[k] = float(silhouette_score(X_ai_unscaled_orig_features.values, labels))

    plt.figure(figsize=(8, 5))
    plt.plot(list(silhouettes_scaled.keys()), list(silhouettes_scaled.values()), marker="o",
             label="standardized, 5 differentiating features (correct)")
    plt.plot(list(silhouettes_unscaled.keys()), list(silhouettes_unscaled.values()), marker="s",
             label="unscaled, original 9-feature set (replicates notebook's scaling bug)")
    plt.xlabel("Number of clusters"); plt.ylabel("Silhouette score")
    plt.title("Tier 3 (ai/ai-long subset): Silhouette vs k - scaled vs. unscaled features")
    plt.legend()
    save_fig("tier3_silhouette_curve.png", output_dir)

    k = min(4, best_k)
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    sil_at_k = float(silhouette_score(X_scaled, cluster_labels))

    df_ai["cluster"] = cluster_labels
    centroid_profile = df_ai.groupby("cluster")[TIER3_FEATURES].mean().round(2)

    if use_speculative_labels:
        anchors = _percentile_anchors(df_ai, TIER3_AI_FEATURES)
        archetype_names = list(TIER3_AI_ARCHETYPES.keys())[:k] if k < 4 else list(TIER3_AI_ARCHETYPES.keys())
        archetype_df = _archetype_matrix({n: TIER3_AI_ARCHETYPES[n] for n in archetype_names}, anchors, TIER3_AI_FEATURES)
        names, distances, margins = _assign_nearest_archetype(kmeans.cluster_centers_, archetype_df, scaler, TIER3_AI_FEATURES)
        label_map = dict(enumerate(names))
    else:
        label_map = {i: f"AI_Category_{i}" for i in range(k)}
        distances, margins = [0.0] * k, [float("inf")] * k

    df_ai["work_load_category"] = df_ai["cluster"].map(label_map)
    non_ai_count = int(non_ai_mask.sum())

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 1], hue=df_ai["work_load_category"], palette="tab10", alpha=0.5, s=12)
    plt.title(f"Tier 3: AI-subset clusters, standardized space (k={k}, silhouette={sil_at_k:.3f})")
    save_fig("tier3_cluster_scatter.png", output_dir)

    class_distribution = df_ai["work_load_category"].value_counts().to_dict()
    class_distribution["Non AI"] = non_ai_count

    non_ai_labels = pd.Series("Non AI", index=df_full.index[non_ai_mask])
    instance_labels = pd.concat([df_ai["work_load_category"], non_ai_labels]).reindex(df_full.index)

    return {
        "n_ai_subset_rows": int(len(df_ai)),
        "n_non_ai_rows": non_ai_count,
        "silhouette_by_k_scaled": silhouettes_scaled,
        "silhouette_by_k_unscaled_orig_features": silhouettes_unscaled,
        "best_k_by_silhouette_scaled": best_k,
        "k_used": k,
        "silhouette_at_k_used_scaled": sil_at_k,
        "silhouette_at_k_used_unscaled_orig_features": silhouettes_unscaled.get(k),
        "cluster_to_label": label_map,
        "archetype_assignment_distance": dict(enumerate(distances)),
        "archetype_assignment_margin": dict(enumerate(margins)),
        "centroid_profile": centroid_profile.to_dict(orient="index"),
        "class_distribution": class_distribution,
        "label_validity_warning": (
            "'Non AI' is now assigned deterministically from Tier 1 (correct, not clustered). The "
            "remaining 4 AI-paradigm labels (Generative/Agentic/Deep Learning/Traditional ML) are "
            "still speculative: even restricted to the gpu_request>0 subset, the Alibaba trace has no "
            "field that distinguishes these paradigms (no token counts, tool-call telemetry, or "
            "model-architecture signal) - they differentiate only on communication pattern "
            "(comm_intensity/rdma_ratio) and disk footprint. Treat them as a discussion annotation, "
            "not a validated finding; the honest deliverable is the clusters and their centroid_profile."
        ),
        "instance_labels": instance_labels,
    }


def build_joint_table(df: pd.DataFrame, tier2_result: dict[str, Any], tier3_result: dict[str, Any]) -> pd.DataFrame:
    """Tier 1 -> Tier 2 and Tier 1 -> Tier 3 are parallel siblings (both conditioned on
    Tier 1's ai/ai-long subset), not a Tier1 -> Tier2 -> Tier3 chain - Tier 3 never reads
    Tier 2's lifecycle label. This joins all three tiers per instance and asserts that
    every ai/ai-long row got a definite (non-null) label in BOTH branches: no AI job is
    ever left unclassified in either tier, even though not every archetype name ends up
    used (see run_tier2/run_tier3's ambiguous-cluster and label-validity notes)."""
    df_full = _with_job_type_rule(df)
    joint = pd.DataFrame({
        "instance_sn": df_full.get("instance_sn", df_full.index),
        "job_type_rule": df_full["job_type_rule"],
        "life_cycle_classification": tier2_result["instance_labels"],
        "work_load_category": tier3_result["instance_labels"],
    })

    ai_mask = joint["job_type_rule"].isin(AI_JOB_TYPES)
    n_ai = int(ai_mask.sum())
    n_missing_tier2 = int(joint.loc[ai_mask, "life_cycle_classification"].isna().sum())
    n_missing_tier3 = int(joint.loc[ai_mask, "work_load_category"].isna().sum())
    if n_missing_tier2 or n_missing_tier3:
        raise AssertionError(
            f"{n_missing_tier2}/{n_ai} ai/ai-long rows missing a Tier 2 label, "
            f"{n_missing_tier3}/{n_ai} missing a Tier 3 label - coverage should always be 100%."
        )

    non_ai_mask = ~ai_mask
    assert joint.loc[non_ai_mask, "life_cycle_classification"].isna().all(), (
        "batch/online rows should never get a Tier 2 lifecycle label - Tier 2 is AI-only."
    )
    assert (joint.loc[non_ai_mask, "work_load_category"] == "Non AI").all(), (
        "batch/online rows must always resolve to 'Non AI' in Tier 3."
    )
    return joint
