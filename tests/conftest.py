import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Synthetic "day" length: the synthetic trace spans ~1e6 s, so the held-out 20% covers
# roughly 8 synthetic days, mirroring the real trace's days 23-31.
SYN_DAY = 25_000.0


@pytest.fixture
def synthetic_raw_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400

    creation_time = np.sort(rng.integers(0, 1_000_000, size=n).astype(float))
    wait = rng.integers(0, 3_600, size=n).astype(float)
    run = rng.integers(600, 200_000, size=n).astype(float)
    scheduled_time = creation_time + wait
    deletion_time = scheduled_time + run

    is_hn = rng.random(n) < 0.35
    df = pd.DataFrame({
        "instance_sn": [f"inst-{i}" for i in range(n)],
        "role": np.where(is_hn, "HN", "CN"),
        "app_name": [f"app_{i}" for i in rng.integers(0, 12, size=n)],
        "creation_time": creation_time,
        "scheduled_time": scheduled_time,
        "deletion_time": deletion_time,
        "cpu_request": np.where(is_hn, rng.integers(2, 24, size=n), rng.integers(24, 96, size=n)).astype(float),
        "gpu_request": np.where(is_hn, 1.0, 0.0),
        "memory_request": rng.uniform(16, 512, size=n),
        "disk_request": rng.uniform(80, 1000, size=n),
        "rdma_request": np.where(is_hn, rng.uniform(20, 90, size=n), rng.uniform(1, 10, size=n)),
        "rdma_limit": np.full(n, 100.0),
        "disk_limit": np.full(n, 2000.0),
    })
    # Missing timestamps among the earliest records, like the real trace's pre-start instances.
    missing_idx = rng.choice(n // 2, size=int(n * 0.2), replace=False)
    df.loc[missing_idx, ["creation_time", "scheduled_time"]] = np.nan
    df.loc[rng.choice(n, size=20, replace=False), "deletion_time"] = np.nan
    return df


@pytest.fixture
def synthetic_df(synthetic_raw_df):
    from digital_twin.data import clean_and_engineer
    return clean_and_engineer(synthetic_raw_df)


@pytest.fixture
def synthetic_parts(synthetic_df):
    from digital_twin.data import make_partitions
    return make_partitions(synthetic_df, day_seconds=SYN_DAY)


@pytest.fixture
def synthetic_train_test(synthetic_parts):
    return synthetic_parts.train, synthetic_parts.heldout
