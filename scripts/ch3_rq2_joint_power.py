#!/usr/bin/env python3
"""Appendix A.2: joint power for H2a-1 (all five dimensions beat persistence)."""
import argparse
import json

from _design_common import load_partitions

from digital_twin.config import RESOURCE_COLS, RESULTS_DIR
from digital_twin.design_power import oracle_role_forecast, rq2_power
from digital_twin.stats_utils import dump_json

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--pseudo", type=int, default=200)
ap.add_argument("--n-boot", type=int, default=300)
args = ap.parse_args()

p = load_partitions()
raw = p.stream[RESOURCE_COLS].to_numpy(dtype=float)
y, pers = raw[len(p.train):], raw[len(p.train) - 1:-1]
o = oracle_role_forecast(p.train, p.heldout, RESOURCE_COLS)
res = rq2_power(y, pers, o, rhos=(0.025, 0.05, 0.10), n_pseudo=args.pseudo, n_boot=args.n_boot, mode="h2a1")
dump_json(res, RESULTS_DIR / "design_rq2_joint_power.json")
print(json.dumps(res, indent=2))
