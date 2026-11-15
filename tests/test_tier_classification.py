from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from digital_twin import tier_classification as tc


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """The 3-tier framework's own fixture (overrides conftest's): continuous GPU requests
    give its small Tier 2 subset enough variety to cluster. The shared conftest fixture
    mirrors the real trace (gpu_request exactly 1 for every HN), which degenerates a
    400-row synthetic Tier 2 subset under XGBoost 3."""
    from digital_twin.data import clean_and_engineer
    rng = np.random.default_rng(0)
    n = 400
    creation_time = rng.integers(0, 1_000_000, size=n).astype(float)
    scheduled_time = creation_time + rng.integers(0, 3_600, size=n)
    deletion_time = scheduled_time + rng.integers(600, 200_000, size=n)
    is_hn = rng.random(n) < 0.35
    df = pd.DataFrame({
        "instance_sn": [f"inst-{i}" for i in range(n)],
        "role": np.where(is_hn, "HN", "CN"),
        "app_name": "app_0",
        "creation_time": creation_time, "scheduled_time": scheduled_time, "deletion_time": deletion_time,
        "cpu_request": rng.uniform(1, 96, size=n),
        "gpu_request": np.where(is_hn, rng.uniform(1, 8, size=n), 0.0),
        "memory_request": rng.uniform(4, 512, size=n),
        "disk_request": rng.uniform(10, 1000, size=n),
        "rdma_request": np.where(is_hn, rng.uniform(20, 90, size=n), rng.uniform(0, 10, size=n)),
        "rdma_limit": np.full(n, 100.0), "disk_limit": np.full(n, 2000.0),
    })
    df.loc[rng.choice(n, size=int(n * 0.2), replace=False), ["creation_time", "scheduled_time"]] = np.nan
    return clean_and_engineer(df)


def test_rule_based_job_type_matches_spec(synthetic_df):
    labels = tc.rule_based_job_type(synthetic_df)
    assert set(labels.unique()) <= {"batch", "ai", "ai-long", "online"}

    gpu_rows = synthetic_df[synthetic_df["gpu_request"] > 0]
    gpu_labels = labels.loc[gpu_rows.index]
    assert set(gpu_labels.unique()) <= {"ai", "ai-long"}


def test_run_tier1_returns_expected_keys(synthetic_train_test, tmp_path: Path):
    train_df, test_df = synthetic_train_test
    out = tc.run_tier1(train_df, test_df, tmp_path)
    for key in [
        "classes", "majority_baseline_accuracy", "random_forest_macro_f1",
        "xgboost_macro_f1", "xgboost_per_class_f1", "best_model", "confusion_matrix",
    ]:
        assert key in out
    assert 0.0 <= out["xgboost_macro_f1"] <= 1.0
    assert (tmp_path / "tier1_confusion_matrix.png").exists()


def test_tier2_clusters_only_ai_subset(synthetic_df, tmp_path: Path):
    out = tc.run_tier2(synthetic_df, tmp_path, k_range=range(2, 6))
    n_ai_true = synthetic_df["role"].eq("HN").sum()
    for key in [
        "n_ai_subset_rows", "silhouette_by_k", "best_k_by_silhouette", "k_used",
        "silhouette_at_k_used", "cluster_to_label", "centroid_profile",
        "xgboost_macro_f1_on_pseudo_labels", "quality_assessment",
    ]:
        assert key in out
    # Tier 2 must only ever cluster gpu_request>0 (ai/ai-long) rows, never batch/online.
    assert out["n_ai_subset_rows"] == n_ai_true
    assert set(out["cluster_to_label"].values()) <= set(tc.TIER2_ARCHETYPES.keys())
    assert (tmp_path / "tier2_silhouette_curve.png").exists()


def test_tier3_non_ai_deterministic_and_scaling_tracked(synthetic_df, tmp_path: Path):
    out = tc.run_tier3(synthetic_df, tmp_path, k_range=range(2, 6))
    n_non_ai_true = synthetic_df["role"].eq("CN").sum()

    assert out["n_non_ai_rows"] == n_non_ai_true
    assert out["class_distribution"]["Non AI"] == n_non_ai_true
    assert "label_validity_warning" in out
    assert "silhouette_at_k_used_scaled" in out
    assert "silhouette_at_k_used_unscaled_orig_features" in out
    # The whole point of the fix: scaled and unscaled silhouette must be tracked
    # separately so the artifact from clustering on raw magnitude is visible.
    assert out["silhouette_at_k_used_scaled"] != out["silhouette_at_k_used_unscaled_orig_features"]
    assert (tmp_path / "tier3_silhouette_curve.png").exists()


def test_tier3_neutral_labels_option(synthetic_df, tmp_path: Path):
    out = tc.run_tier3(synthetic_df, tmp_path, k_range=range(2, 6), use_speculative_labels=False)
    ai_labels = {v for k, v in out["cluster_to_label"].items()}
    assert ai_labels == {f"AI_Category_{i}" for i in range(out["k_used"])}
    assert out["class_distribution"]["Non AI"] > 0


def test_build_joint_table_full_coverage_and_parallel_siblings(synthetic_df, tmp_path: Path):
    tier2 = tc.run_tier2(synthetic_df, tmp_path, k_range=range(2, 6))
    tier3 = tc.run_tier3(synthetic_df, tmp_path, k_range=range(2, 6))
    joint = tc.build_joint_table(synthetic_df, tier2, tier3)

    ai_mask = joint["job_type_rule"].isin(tc.AI_JOB_TYPES)
    assert joint.loc[ai_mask, "life_cycle_classification"].notna().all()
    assert joint.loc[ai_mask, "work_load_category"].notna().all()
    assert joint.loc[~ai_mask, "life_cycle_classification"].isna().all()
    assert (joint.loc[~ai_mask, "work_load_category"] == "Non AI").all()
    assert len(joint) == len(synthetic_df)
