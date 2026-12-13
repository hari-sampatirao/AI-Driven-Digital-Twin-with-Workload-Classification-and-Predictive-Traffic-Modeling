#!/usr/bin/env python3
"""Export paired, per-job Reactive-FGD vs Forecast-FGD placement audits for RQ3.

Run from the repository root after installing requirements and ensuring the trace and
results/frozen_layer12.npz are present. Does not retrain Layer 1 or Layer 2.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from digital_twin import data, rq3_scheduling
from digital_twin.config import RESULTS_DIR, RQ3_SEEDS, SIZING_TARGET, RESOURCE_COLS
from digital_twin.simulator import simulate

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
ap.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "placement_audit")
ap.add_argument("--seeds", type=int, nargs="*", default=RQ3_SEEDS)
args = ap.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

summary = json.loads((args.results_dir / "summary.json").read_text())
frozen = summary["frozen_layer12"]
frozen_path = args.results_dir / frozen["file"]
from digital_twin.stats_utils import sha256_file
if sha256_file(frozen_path) != frozen["sha256"]:
    raise SystemExit(f"Checksum mismatch for {frozen_path}; refusing non-frozen forecasts.")

parts = data.make_partitions(data.load_and_prepare())
data.verify_partitions(parts)
z = np.load(frozen_path, allow_pickle=False)
if not np.array_equal(z["heldout_instance_sn"], parts.heldout["instance_sn"].to_numpy().astype(str)):
    raise SystemExit("Frozen forecast does not align with held-out partition.")
forecasts = dict(zip(parts.heldout["instance_sn"], z["layer2_forecast"]))

all_rows = []
for seed in args.seeds:
    w = rq3_scheduling.make_window(parts, seed)
    pools = rq3_scheduling.build_pools(parts, w["live"], w["start"], w["end"], SIZING_TARGET)
    policy_rows = {}
    for policy in ("Reactive-FGD", "Forecast-FGD"):
        result = simulate(policy, w["initial"], w["arrivals"], pools, w["start"], w["measure"],
                          w["end"], forecasts=forecasts if policy == "Forecast-FGD" else None, audit=True)
        rows = result.placement_audit
        for row in rows:
            row["run_seed"] = seed
            row["window_start"] = float(w["start"])
            row["window_end"] = float(w["end"])
        policy_rows[policy] = pd.DataFrame(rows)
    reactive = policy_rows["Reactive-FGD"]
    forecast = policy_rows["Forecast-FGD"]
    paired = reactive.merge(forecast, on="job_id", how="outer", suffixes=("_reactive", "_forecast"),
                            validate="one_to_one")
    paired["run_seed"] = seed
    paired["same_server"] = paired["selected_server_reactive"].eq(paired["selected_server_forecast"])
    paired["same_queue_status"] = paired["queued_reactive"].eq(paired["queued_forecast"])
    paired["waiting_time_delta_forecast_minus_reactive_s"] = (
        paired["waiting_time_s_forecast"] - paired["waiting_time_s_reactive"])
    paired.to_csv(args.output_dir / f"rq3_paired_placement_audit_seed_{seed}.csv.gz", index=False)
    all_rows.append(paired)
    print(f"seed={seed}: {len(paired)} paired job records")

combined = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
combined.to_csv(args.output_dir / "rq3_paired_placement_audit_all_runs.csv.gz", index=False)
metadata = {
    "seeds": args.seeds, "policies": ["Reactive-FGD", "Forecast-FGD"],
    "same_window_and_initial_state": True, "pool_sizing_target": SIZING_TARGET,
    "forecast_source": frozen["file"], "forecast_sha256_verified": True,
    "resource_dimensions": RESOURCE_COLS,
    "note": "Waiting times for jobs still queued at window end are right-censored, not completed waits. "
            "The two policies are replayed independently from the same initial state and arrivals; "
            "placement histories may diverge after their first different decision."
}
(args.output_dir / "audit_metadata.json").write_text(json.dumps(metadata, indent=2))
print(f"Wrote {len(combined)} paired records to {args.output_dir}")
