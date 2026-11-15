import numpy as np
import pytest

from digital_twin.config import RQ1_FEATURES
from digital_twin.data import IntegrityError, chronological_split, verify_dataset, verify_partitions


def test_clean_and_engineer_produces_expected_columns(synthetic_df):
    for col in ["arrival_time", "service_time", "time_imputed", "gpu_cpu_ratio", "cpu_memory_ratio",
                "memory_disk_ratio", "run_time_minutes", "workload_class"]:
        assert col in synthetic_df.columns


def test_primary_features_are_request_time_only():
    assert len(RQ1_FEATURES) == 8
    assert "run_time_minutes" not in RQ1_FEATURES


def test_no_listwise_deletion_from_missing_timestamps(synthetic_raw_df, synthetic_df):
    assert len(synthetic_df) == len(synthetic_raw_df)
    assert synthetic_df["time_imputed"].sum() == synthetic_raw_df["creation_time"].isna().sum()


def test_imputation_never_alters_requests(synthetic_raw_df, synthetic_df):
    for c in ["cpu_request", "gpu_request", "rdma_request", "memory_request", "disk_request"]:
        assert np.array_equal(synthetic_raw_df[c].to_numpy(), synthetic_df[c].to_numpy())


def test_workload_class_matches_role(synthetic_df):
    assert (synthetic_df.loc[synthetic_df["role"] == "HN", "workload_class"] == 1).all()
    assert (synthetic_df.loc[synthetic_df["role"] == "CN", "workload_class"] == 0).all()


def test_split_is_by_arrival(synthetic_df):
    train, test, idx = chronological_split(synthetic_df, 0.8)
    assert len(train) + len(test) == len(synthetic_df) and idx == len(train)
    assert train["arrival_time"].max() <= test["arrival_time"].min()
    assert not test["time_imputed"].any()          # imputed arrivals (t=0) all fall in training


def test_partitions_pass_structural_checks(synthetic_parts):
    out = verify_partitions(synthetic_parts, expected=None)
    assert out["passed"]
    p = synthetic_parts
    assert len(p.pilot) + len(p.evaluation) == len(p.heldout)
    assert (p.pilot["arrival_time"] < p.pilot_end).all()
    assert (p.evaluation["arrival_time"] >= p.pilot_end).all()


def test_verify_partitions_halts_on_count_mismatch(synthetic_parts):
    with pytest.raises(IntegrityError):
        verify_partitions(synthetic_parts)          # real-trace counts do not match synthetic data


def test_verify_dataset_structural_and_counts(synthetic_raw_df):
    assert verify_dataset(synthetic_raw_df, expected=None)["passed"]
    with pytest.raises(IntegrityError):
        verify_dataset(synthetic_raw_df)            # 400 != 23,871
    bad = synthetic_raw_df.copy()
    bad.loc[0, "cpu_request"] = 0                   # non-positive ratio denominator
    with pytest.raises(IntegrityError, match="non-positive cpu_request"):
        verify_dataset(bad, expected=None)
