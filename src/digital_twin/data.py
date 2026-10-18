from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_PATH, TRAIN_FRACTION


def load_raw_data(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Chapter 3 preprocessing: time-zero imputation (not listwise deletion) for the
    ~30.5% of instances missing creation_time/scheduled_time (existed before trace
    start), and right-censoring imputation for deletion_time (deleted after trace end)."""
    df = df.copy()

    df["creation_time"] = df["creation_time"].fillna(0)
    df["scheduled_time"] = df["scheduled_time"].fillna(0)
    df["deletion_time"] = df["deletion_time"].fillna(df["deletion_time"].max())

    df["wait_time"] = (df["scheduled_time"] - df["creation_time"]).clip(lower=0)
    df["run_time"] = (df["deletion_time"] - df["scheduled_time"]).clip(lower=1.0)
    df["total_lifetime"] = (df["deletion_time"] - df["creation_time"]).clip(lower=1.0)
    df["wait_time_hours"] = df["wait_time"] / 3600
    df["run_time_hours"] = df["run_time"] / 3600
    df["run_time_minutes"] = df["run_time"] / 60

    df["gpu_cpu_ratio"] = df["gpu_request"] / (df["cpu_request"] + 1e-9)
    df["cpu_gpu_ratio"] = df["cpu_request"] / (df["gpu_request"] + 1e-9)
    df["cpu_memory_ratio"] = df["cpu_request"] / (df["memory_request"] + 1e-9)
    df["memory_disk_ratio"] = df["memory_request"] / (df["disk_request"] + 1e-9)
    df["mem_disk_ratio"] = df["memory_disk_ratio"]
    df["comm_intensity"] = df["rdma_request"] / (df["cpu_request"] + df["gpu_request"] + 1e-9)
    df["rdma_ratio"] = df["rdma_request"] / (df["memory_request"] + 1e-9)
    df["disk_ratio"] = df["disk_request"] / (df["memory_request"] + 1e-9)
    df["memory_cpu_ratio"] = df["memory_request"] / (df["cpu_request"] + 1e-9)
    df["rdma_gap"] = df["rdma_limit"] - df["rdma_request"]
    df["disk_gap"] = df["disk_limit"] - df["disk_request"]
    df["gpu_presence"] = (df["gpu_request"] > 0).astype(int)

    df["workload_class"] = (df["role"] == "HN").astype(int)
    return df


def load_and_prepare(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    return clean_and_engineer(load_raw_data(path))


def chronological_split(df: pd.DataFrame, train_fraction: float = TRAIN_FRACTION) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Sort by scheduled_time and split 80/20 preserving temporal order (no look-ahead
    bias), per Chapter 3's chronological train/test protocol shared across all three
    modeling layers."""
    df_sorted = df.sort_values("scheduled_time").reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_fraction)
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy(), split_idx
