#!/usr/bin/env python3
"""Appendix A.1: RQ1 precision simulation (mean 95% CI half-width of Delta_F1)."""
import argparse
import json

from _design_common import load_partitions

from digital_twin.config import RESULTS_DIR
from digital_twin.design_power import rq1_precision
from digital_twin.stats_utils import dump_json

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--replicates", type=int, default=200)
ap.add_argument("--n-boot", type=int, default=1_000)
args = ap.parse_args()

p = load_partitions()
res = rq1_precision(p.heldout["workload_class"].to_numpy(), p.heldout["app_name"].to_numpy(),
                    n_rep=args.replicates, n_boot=args.n_boot)
dump_json(res, RESULTS_DIR / "design_rq1_precision.json")
print(json.dumps(res, indent=2))
