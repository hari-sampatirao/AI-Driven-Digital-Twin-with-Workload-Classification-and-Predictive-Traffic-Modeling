from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_DATA_PATH = DATA_RAW_DIR / "disaggregated_DLRM_trace.csv"

RANDOM_SEED = 42
SEEDS = [42, 43, 44, 45, 46]
# RQ3's two-tailed Wilcoxon test (Bonferroni-corrected, alpha=.0167) cannot reach
# significance at n=5 or n=6 regardless of effect size (minimum achievable two-tailed
# p is 0.0625 and 0.03125 respectively); n=10 gives a comfortable margin (min p=0.00195).
# Confirmed on real data: all three baselines significant at p=0.001953125, H3(a) fully met.
RQ3_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

RESOURCE_COLS = ["cpu_request", "gpu_request", "rdma_request", "memory_request", "disk_request"]
RESOURCE_NAMES = ["CPU", "GPU", "RDMA", "Memory", "Disk"]

# Chapter 3, Table 1: nine-dimensional Layer 1 (XGBoost) input vector.
RQ1_FEATURES = [
    "cpu_request", "gpu_request", "rdma_request", "memory_request", "disk_request",
    "gpu_cpu_ratio", "cpu_memory_ratio", "memory_disk_ratio", "run_time_minutes",
]

MAPE_THRESHOLD = 5.0
WINDOW_SIZE = 12
LOOKBACK_SENSITIVITY = [6, 12, 24]
TRAIN_FRACTION = 0.80
