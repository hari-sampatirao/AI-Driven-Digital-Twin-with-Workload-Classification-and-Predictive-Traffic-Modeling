"""Data preparation (Chapter 3, Data Collection Procedures, steps a-f) and the
executable integrity checks of Appendix A.5 (verify_dataset, verify_partitions)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .config import (
    DAY_SECONDS, DEFAULT_DATA_PATH, EXPECTED_COUNTS, PILOT_BLOCK_DAYS, RATIO_EPS,
    RESOURCE_COLS, TRAIN_FRACTION,
)

REQUEST_COLS = RESOURCE_COLS
TIME_COLS = ["creation_time", "scheduled_time", "deletion_time"]


class IntegrityError(RuntimeError):
    """Raised by the Appendix A.5 checks; the pipeline halts rather than dropping records."""


# --- (a)-(b) retrieve and normalise -------------------------------------------------

def load_raw_data(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def verify_dataset(df: pd.DataFrame, expected: dict | None = EXPECTED_COUNTS) -> dict:
    """Appendix A.5 dataset checks, run on the raw (pre-imputation) frame.

    Structural checks always run. Count checks (records, roles, applications) run when
    `expected` is given; pass None for synthetic data. Raises IntegrityError listing
    every failure, so no record is silently corrected or excluded.
    """
    failures: list[str] = []
    n = len(df)

    if df["instance_sn"].nunique() != n:
        failures.append(f"instance identifiers not unique ({df['instance_sn'].nunique()} unique of {n})")
    for col in ["role", "app_name", *REQUEST_COLS]:
        n_null = int(df[col].isna().sum())
        if n_null:
            failures.append(f"{n_null} nulls in {col}")
    bad_roles = set(df["role"].dropna().unique()) - {"CN", "HN"}
    if bad_roles:
        failures.append(f"unexpected role values {sorted(bad_roles)}")

    req = df[REQUEST_COLS].to_numpy(dtype=float)
    if (~np.isfinite(req)).any():
        failures.append("non-finite request values")
    if (req < 0).any():
        failures.append("negative request values")
    for col in ["cpu_request", "memory_request", "disk_request"]:   # ratio denominators
        n_bad = int((df[col] <= 0).sum())
        if n_bad:
            failures.append(f"{n_bad} non-positive {col} (ratio denominator)")

    both = df["creation_time"].notna() & df["scheduled_time"].notna()
    n_bad = int((df.loc[both, "scheduled_time"] < df.loc[both, "creation_time"]).sum())
    if n_bad:
        failures.append(f"{n_bad} scheduled before creation")
    both = df["scheduled_time"].notna() & df["deletion_time"].notna()
    n_bad = int((df.loc[both, "deletion_time"] < df.loc[both, "scheduled_time"]).sum())
    if n_bad:
        failures.append(f"{n_bad} deletion before scheduled")

    role_counts = df["role"].value_counts().to_dict()
    n_apps = int(df["app_name"].nunique())
    if expected is not None:
        if n != expected["n_records"]:
            failures.append(f"record count {n} != {expected['n_records']}")
        for role, cnt in expected["role_counts"].items():
            if role_counts.get(role, 0) != cnt:
                failures.append(f"{role} count {role_counts.get(role, 0)} != {cnt}")
        if n_apps != expected["n_applications"]:
            failures.append(f"application count {n_apps} != {expected['n_applications']}")

    if failures:
        raise IntegrityError("verify_dataset failed:\n  - " + "\n  - ".join(failures))
    return {"n_records": n, "role_counts": role_counts, "n_applications": n_apps, "passed": True}


# --- (c)-(d) imputation and features ------------------------------------------------

def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Time-zero imputation (missing creation/scheduled -> 0, missing deletion -> trace
    end) and feature construction. No record is dropped and no request value is altered."""
    df = df.copy()
    df["time_imputed"] = df["creation_time"].isna() | df["scheduled_time"].isna()
    df["deletion_imputed"] = df["deletion_time"].isna()
    trace_end = float(np.nanmax(df[TIME_COLS].to_numpy(dtype=float)))

    df["creation_time"] = df["creation_time"].fillna(0.0)
    df["scheduled_time"] = df["scheduled_time"].fillna(0.0)
    df["deletion_time"] = df["deletion_time"].fillna(trace_end)
    df["arrival_time"] = df["creation_time"]                      # A.4: arrival = creation
    df["service_time"] = (df["deletion_time"] - df["scheduled_time"]).clip(lower=0.0)

    df["wait_time"] = (df["scheduled_time"] - df["creation_time"]).clip(lower=0)
    df["run_time"] = (df["deletion_time"] - df["scheduled_time"]).clip(lower=1.0)
    df["total_lifetime"] = (df["deletion_time"] - df["creation_time"]).clip(lower=1.0)
    df["wait_time_hours"] = df["wait_time"] / 3600
    df["run_time_hours"] = df["run_time"] / 3600
    df["run_time_minutes"] = df["run_time"] / 60       # retrospective sensitivity only

    # The three engineered request-time ratios (Table 1). Each denominator is positive
    # in every record (checked by verify_dataset); RATIO_EPS guards anyway.
    df["gpu_cpu_ratio"] = df["gpu_request"] / (df["cpu_request"] + RATIO_EPS)
    df["cpu_memory_ratio"] = df["cpu_request"] / (df["memory_request"] + RATIO_EPS)
    df["memory_disk_ratio"] = df["memory_request"] / (df["disk_request"] + RATIO_EPS)

    # Extra columns used only by the separate 3-tier classification framework.
    df["cpu_gpu_ratio"] = df["cpu_request"] / (df["gpu_request"] + RATIO_EPS)
    df["mem_disk_ratio"] = df["memory_disk_ratio"]
    df["comm_intensity"] = df["rdma_request"] / (df["cpu_request"] + df["gpu_request"] + RATIO_EPS)
    df["rdma_ratio"] = df["rdma_request"] / (df["memory_request"] + RATIO_EPS)
    df["disk_ratio"] = df["disk_request"] / (df["memory_request"] + RATIO_EPS)
    df["memory_cpu_ratio"] = df["memory_request"] / (df["cpu_request"] + RATIO_EPS)
    if "rdma_limit" in df:
        df["rdma_gap"] = df["rdma_limit"] - df["rdma_request"]
    if "disk_limit" in df:
        df["disk_gap"] = df["disk_limit"] - df["disk_request"]
    df["gpu_presence"] = (df["gpu_request"] > 0).astype(int)

    df["workload_class"] = (df["role"] == "HN").astype(int)
    return df


def load_and_prepare(path: Path | str = DEFAULT_DATA_PATH, expected: dict | None = EXPECTED_COUNTS) -> pd.DataFrame:
    raw = load_raw_data(path)
    verify_dataset(raw, expected)
    return clean_and_engineer(raw)


# --- (e) chronological split and partitions -----------------------------------------

def chronological_split(
    df: pd.DataFrame, train_fraction: float = TRAIN_FRACTION, sort_col: str = "arrival_time",
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """80/20 split by arrival order (stable sort, so time-zero-imputed records keep file
    order and all fall in training). `sort_col` exists only so the older 3-tier framework
    can keep its original scheduled_time ordering."""
    df_sorted = df.sort_values(sort_col, kind="stable").reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_fraction)
    return df_sorted.iloc[:split_idx].copy(), df_sorted.iloc[split_idx:].copy(), split_idx


@dataclass
class Partitions:
    """Table 3 partitions. `heldout_start` is the arrival time the chapter calls day 23.0."""
    stream: pd.DataFrame          # all instances in arrival order (Layer 2 sequences)
    train: pd.DataFrame
    heldout: pd.DataFrame
    pilot: pd.DataFrame
    evaluation: pd.DataFrame
    heldout_start: float
    pilot_end: float
    day_seconds: float

    def day(self, t: float) -> float:
        """Convert an absolute trace time to the chapter's day labelling (held-out start = 23.0)."""
        return 23.0 + (t - self.heldout_start) / self.day_seconds


def make_partitions(
    df: pd.DataFrame, train_fraction: float = TRAIN_FRACTION,
    pilot_days: float = PILOT_BLOCK_DAYS, day_seconds: float = DAY_SECONDS,
) -> Partitions:
    train, heldout, _ = chronological_split(df, train_fraction)
    stream = pd.concat([train, heldout], ignore_index=True)
    heldout_start = float(heldout["arrival_time"].iloc[0])
    pilot_end = heldout_start + pilot_days * day_seconds
    in_pilot = heldout["arrival_time"] < pilot_end
    return Partitions(
        stream=stream, train=train, heldout=heldout,
        pilot=heldout[in_pilot].copy(), evaluation=heldout[~in_pilot].copy(),
        heldout_start=heldout_start, pilot_end=pilot_end, day_seconds=day_seconds,
    )


def verify_partitions(p: Partitions, expected: dict | None = EXPECTED_COUNTS) -> dict:
    """Appendix A.5 partition checks: sizes, imputed records only in training,
    chronological order, and no instance in two partitions."""
    failures: list[str] = []
    n_imp_train = int(p.train["time_imputed"].sum())
    n_imp_heldout = int(p.heldout["time_imputed"].sum())
    if n_imp_heldout:
        failures.append(f"{n_imp_heldout} time-zero-imputed records in the held-out partition")
    if p.train["arrival_time"].max() > p.heldout["arrival_time"].min():
        failures.append("training arrivals overlap held-out arrivals (not chronological)")
    if not p.stream["arrival_time"].is_monotonic_increasing:
        failures.append("stream not in arrival order")
    ids = [set(x["instance_sn"]) for x in (p.train, p.pilot, p.evaluation)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        failures.append("an instance appears in more than one partition")
    if len(p.pilot) + len(p.evaluation) != len(p.heldout):
        failures.append("pilot + evaluation != held-out")

    counts = {
        "n_train": len(p.train), "n_imputed": n_imp_train, "n_heldout": len(p.heldout),
        "n_pilot": len(p.pilot), "n_evaluation": len(p.evaluation),
    }
    if expected is not None:
        for key, val in counts.items():
            if val != expected[key]:
                failures.append(f"{key} {val} != {expected[key]}")
    if failures:
        raise IntegrityError("verify_partitions failed:\n  - " + "\n  - ".join(failures))
    return {**counts, "heldout_start_day": 23.0, "passed": True}


# --- (f) scaling ----------------------------------------------------------------------

def fit_minmax(train: pd.DataFrame, cols: list[str] = RESOURCE_COLS) -> MinMaxScaler:
    """MinMax scaling fitted on the training partition only, then applied to both."""
    return MinMaxScaler().fit(train[cols].to_numpy(dtype=float))
