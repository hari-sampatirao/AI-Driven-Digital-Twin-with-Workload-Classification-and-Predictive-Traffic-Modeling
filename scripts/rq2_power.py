#!/usr/bin/env python3
"""Appendix A.2: pairwise power for H2a-2 (RDMA WAPE reduction, two-tailed alpha = .05)."""
import argparse
import json

from _design_common import load_partitions

from digital_twin.config import RESOURCE_COLS, RESULTS_DIR
from digital_twin.design_power import oracle_role_forecast, rq2_power
from digital_twin.stats_utils import dump_json

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--pseudo", type=int, default=300)
ap.add_argument("--n-boot", type=int, default=300)
args = ap.parse_args()

p = load_partitions()
raw = p.stream[RESOURCE_COLS].to_numpy(dtype=float)
y, pers = raw[len(p.train):], raw[len(p.train) - 1:-1]
o = oracle_role_forecast(p.train, p.heldout, RESOURCE_COLS)
res = rq2_power(y, pers, o, rhos=(0.025, 0.05), n_pseudo=args.pseudo, n_boot=args.n_boot,
                dims=[RESOURCE_COLS.index("rdma_request")], mode="h2a2")
dump_json(res, RESULTS_DIR / "design_rq2_pairwise_power.json")
print(json.dumps(res, indent=2))
