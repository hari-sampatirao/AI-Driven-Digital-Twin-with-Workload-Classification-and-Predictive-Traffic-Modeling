#!/usr/bin/env python3
"""Re-run the pilot and RQ3 from the frozen Layer 1-2 artifacts (results/frozen_layer12.npz),
without retraining, then update results/summary.json and summary.txt in place.

The checksum in summary.json is verified first, so this only ever uses the forecast that
was frozen before the original pilot run.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from digital_twin import data, pilot_fgd, report, rq3_scheduling
from digital_twin.config import FIGURES_DIR, N_BOOTSTRAP, RESOURCE_COLS, RESULTS_DIR, RQ3_SEEDS, SIZING_SENSITIVITY
from digital_twin.stats_utils import dump_json, sha256_file

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
ap.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
args = ap.parse_args()

summary = json.loads((args.results_dir / "summary.json").read_text())
frozen = summary["frozen_layer12"]
path = args.results_dir / frozen["file"]
if sha256_file(path) != frozen["sha256"]:
    sys.exit(f"Checksum mismatch for {path}: refusing to use a forecast that is not the frozen one.")

parts = data.make_partitions(data.load_and_prepare())
data.verify_partitions(parts)
z = np.load(path, allow_pickle=False)
if not np.array_equal(z["heldout_instance_sn"], parts.heldout["instance_sn"].to_numpy().astype(str)):
    sys.exit("Frozen forecast does not align with the held-out partition.")
forecasts = dict(zip(parts.heldout["instance_sn"], z["layer2_forecast"]))

oracle = dict(zip(parts.heldout["instance_sn"], parts.heldout[RESOURCE_COLS].to_numpy(dtype=float)))
pilot = pilot_fgd.run_pilot(parts, forecasts, frozen, oracle=oracle)
dump_json(pilot, args.results_dir / "pilot_log.json")
print(f"Pilot: {pilot['outcome']}")

summary["pilot"] = pilot
summary["rq3"] = rq3_scheduling.run(parts, forecasts, args.figures_dir, seeds=RQ3_SEEDS,
                                    framework_validated=pilot["validated"], sizing_sensitivity=SIZING_SENSITIVITY,
                                    exclude_imputed_sensitivity=True, n_boot=N_BOOTSTRAP)
text = report.build_summary(summary["rq1"], summary["rq2"], pilot, summary["rq3"])
print(text)
dump_json(summary, args.results_dir / "summary.json")
(args.results_dir / "summary.txt").write_text(text)
