"""Constants for the Chapter 3 (final) protocol.

Every number here is taken from Hariprasad_Sampatirao_final_Chapter3.pdf; the section
or table it comes from is noted alongside it.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_DATA_PATH = DATA_RAW_DIR / "disaggregated_DLRM_trace.csv"

# --- Seeds (Statistical and Computational Software) --------------------------------
RANDOM_SEED = 42                      # primary seed (confirmatory tests, forecaster choice)
SEEDS = [42, 43, 44, 45, 46]          # five model replications (Layers 1-2)
RQ3_SEEDS = list(range(42, 52))       # ten matched simulation runs (RQ3)

# --- Resource fields and features (Variables and Operational Definitions) ----------
RESOURCE_COLS = ["cpu_request", "gpu_request", "rdma_request", "memory_request", "disk_request"]
RESOURCE_NAMES = ["CPU", "GPU", "RDMA", "Memory", "Disk"]
RATIO_EPS = 1e-9

# Eight-dimensional request-time Layer 1 input vector. run_time_minutes is known only
# after service ends, so it is excluded and used only in a retrospective sensitivity run.
RQ1_FEATURES = [
    "cpu_request", "gpu_request", "rdma_request", "memory_request", "disk_request",
    "gpu_cpu_ratio", "cpu_memory_ratio", "memory_disk_ratio",
]
RQ1_GPU_FEATURES = ["gpu_request", "gpu_cpu_ratio"]           # dropped in the ablation
RQ1_RETROSPECTIVE_FEATURE = "run_time_minutes"
SHAP_EXPECTED_DRIVERS = ["gpu_request", "rdma_request", "gpu_cpu_ratio"]
F1_BENCHMARK = 0.90                                            # descriptive reference only

# --- Layer 2 -------------------------------------------------------------------------
WINDOW_SIZE = 12                      # 12-step look-back
VALIDATION_TAIL_FRACTION = 0.15       # last 2,863 of 19,084 training sequences (Table 3)
MAPE_BENCHMARK = 5.0                  # Rasheed et al. (2020); descriptive only

# --- Partitions (Population and Sampling; Table 3) -----------------------------------
TRAIN_FRACTION = 0.80
DAY_SECONDS = 86_400.0
# "Day 23.0" is the first held-out arrival. The pilot block spans the first two days of
# the held-out partition (days 23-25) and the evaluation block the remainder (25-31).
PILOT_BLOCK_DAYS = 2.0
PILOT_SEGMENT_SIZE = 400
PILOT_N_SEGMENTS = 4
PILOT_MAX_RETESTS = 3
PILOT_T1_TOLERANCE = 1.05             # candidate mean stranded share <= 1.05 x reference
PILOT_T2_TOLERANCE = 1.10             # candidate P95 stranded share <= 1.10 x reference
PILOT_RATIO_OFFSET = 0.01             # added to both series before T1/T2 ratios (A.3)
PILOT_TRANSIENT_FRACTION = 0.25       # first 25% of segment placements excluded (A.3)
PILOT_MIN_PLACEMENTS = 20             # fewer post-transient placements -> cycle fails

# Expected counts for the executable integrity checks (Appendix A.5).
EXPECTED_COUNTS = {
    "n_records": 23_871,
    "role_counts": {"CN": 16_485, "HN": 7_386},
    "n_applications": 156,
    "n_train": 19_096,
    "n_imputed": 7_280,
    "n_heldout": 4_775,
    "n_pilot": 1_631,
    "n_evaluation": 3_144,
}

# --- Inference (Data Analysis Plan) --------------------------------------------------
N_BOOTSTRAP = 10_000
CI_LEVEL = 0.95
MIN_BLOCK_LENGTH = 13                 # RQ2 overlap minimum, also the RQ1 floor
MAX_BLOCK_LENGTH = 104
SENSITIVITY_BLOCK_LENGTHS = [13, 26, 52, 104]
WILCOXON_STRIDES = [13, 26, 52]       # RQ2 H2a-2 sensitivity analyses
CV_THRESHOLD = 10.0                   # study-defined reproducibility criterion (%)

# --- Layer 3 / RQ3 (Data Collection Procedures; Appendix A.4) ------------------------
RQ3_WINDOW_DAYS = 4.0
# Window starts are uniform in days 25-27, i.e. 2-4 days after the held-out start
# ("day 23.0"), so every window lies in the evaluation block.
RQ3_START_OFFSET_DAYS = (2.0, 4.0)
RQ3_TRANSIENT_DAYS = 0.5
GPUS_PER_HN_NODE = 8
NODE_CAPACITY_MULTIPLIER = 8          # x the 95th-percentile training request
SIZING_QUANTILE = 0.95                # of concurrent demand
SIZING_TARGET = 0.90                  # P95 concurrent demand at 90% of capacity
SIZING_SENSITIVITY = [0.80, 0.95]
FGD_RECENT_ARRIVALS = 100
UTIL_THRESHOLD = 0.80                 # Utilization-Threshold baseline
LATENCY_UNDEFINED_BELOW_S = 1.0
UTILIZATION_REFERENCE_PCT = 18.0      # descriptive practical reference vs Round-Robin
LATENCY_REFERENCE_PCT = 42.0          # descriptive practical reference vs Round-Robin
ENERGY_REFERENCE_PCT = 12.0           # descriptive secondary target
RQ3_BASELINES = ["Round-Robin", "First-Fit-Decreasing", "Utilization-Threshold"]
FRAMEWORK = "Forecast-FGD"
REACTIVE_FGD = "Reactive-FGD"         # descriptive ablation (FGD without lookahead)
