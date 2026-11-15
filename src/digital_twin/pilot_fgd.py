"""FGD proof-of-concept pilot (Chapter 3, Reliability and Validity of Instrumentation;
Appendix A.3).

Purpose: confirm that forecast-driven FGD (candidate) preserves FGD's logic relative to
reactive FGD (reference). Sample: the pilot block (days 23-25) cut into four disjoint,
contiguous 400-instance segments in arrival order; the first cycle uses segment 1 and
each retest the next. Each segment is replayed from the true cluster state, with pools
sized on the pilot block only.

Success (tolerances fixed in config before any run):
  F1  no placement over-allocates any dimension of any node
  F2  every segment arrival is placed
  T1  (mean_candidate + 0.01) <= 1.05 x (mean_reference + 0.01)
  T2  (P95_candidate + 0.01)  <= 1.10 x (P95_reference + 0.01)
on the HN fragmentation-share series recorded after each placement of a segment
arrival, excluding initial-state placements and the first 25% of segment placements;
fewer than 20 post-transient placements makes the cycle undefined (fail).

Layers 1-2 must be frozen (forecast saved and checksummed) before the first cycle.
Only the Layer 2-to-FGD interface may be revised between cycles, with each revision
logged and approved by the dissertation chair, so this module never revises anything
itself: a retest simply runs the unchanged interface on the next unused segment.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import (
    FRAMEWORK, PILOT_MAX_RETESTS, PILOT_MIN_PLACEMENTS, PILOT_N_SEGMENTS, PILOT_RATIO_OFFSET,
    PILOT_SEGMENT_SIZE, PILOT_T1_TOLERANCE, PILOT_T2_TOLERANCE, PILOT_TRANSIENT_FRACTION,
    REACTIVE_FGD, SIZING_TARGET,
)
from .data import Partitions
from .rq3_scheduling import build_pools, running_at
from .simulator import simulate


def _post_transient(series: list) -> np.ndarray:
    seg = np.array([v for is_seg, v in series if is_seg])
    return seg[int(np.floor(len(seg) * PILOT_TRANSIENT_FRACTION)):]


def run_cycle(parts: Partitions, segment_idx: int, forecasts: dict, pools: dict, oracle: dict | None = None,
              segment_size: int = PILOT_SEGMENT_SIZE) -> dict:
    seg = parts.pilot.iloc[segment_idx * segment_size:(segment_idx + 1) * segment_size]
    t0 = float(seg["arrival_time"].iloc[0])
    t1 = float(seg["arrival_time"].iloc[-1]) + 1.0
    initial = running_at(parts.stream, t0)

    def go(policy, fc):
        return simulate(policy, initial, seg, pools, t0, t0, t1, forecasts=fc, record_frag=True)

    cand, ref = go(FRAMEWORK, forecasts), go(REACTIVE_FGD, None)
    c, r = _post_transient(cand.frag_series), _post_transient(ref.frag_series)
    out = {
        "segment": segment_idx + 1,
        "positions": [segment_idx * segment_size + 1, (segment_idx + 1) * segment_size],
        "start_day": parts.day(t0), "n_initial_state": int(len(initial)),
        "n_post_transient_placements": {"candidate": int(len(c)), "reference": int(len(r))},
        "F1_over_allocations": {"candidate": cand.over_allocations, "reference": ref.over_allocations},
        "F2_never_started": {"candidate": cand.never_started, "reference": ref.never_started},
    }
    defined = len(c) >= PILOT_MIN_PLACEMENTS and len(r) >= PILOT_MIN_PLACEMENTS
    if defined:
        mc, mr = c.mean() + PILOT_RATIO_OFFSET, r.mean() + PILOT_RATIO_OFFSET
        pc, pr = np.percentile(c, 95) + PILOT_RATIO_OFFSET, np.percentile(r, 95) + PILOT_RATIO_OFFSET
        out.update({
            "T1": {"candidate_mean": float(c.mean()), "reference_mean": float(r.mean()), "ratio": float(mc / mr),
                   "tolerance": PILOT_T1_TOLERANCE, "pass": bool(mc <= PILOT_T1_TOLERANCE * mr)},
            "T2": {"candidate_p95": float(np.percentile(c, 95)), "reference_p95": float(np.percentile(r, 95)),
                   "ratio": float(pc / pr), "tolerance": PILOT_T2_TOLERANCE, "pass": bool(pc <= PILOT_T2_TOLERANCE * pr)},
        })
    out["defined"] = bool(defined)
    out["passed"] = bool(defined and cand.over_allocations == 0 and cand.never_started == 0
                         and out["T1"]["pass"] and out["T2"]["pass"])
    if oracle is not None:      # diagnostic only, never part of the decision
        orc = _post_transient(go(FRAMEWORK, oracle).frag_series)
        out["oracle_diagnostic_mean"] = float(orc.mean()) if len(orc) else None
    return out


def run_pilot(parts: Partitions, forecasts: dict, frozen_checksums: dict, oracle: dict | None = None,
              segment_size: int = PILOT_SEGMENT_SIZE) -> dict:
    if not frozen_checksums:
        raise RuntimeError("Layers 1-2 must be frozen (forecast saved and checksummed) before the first pilot run.")
    t0 = float(parts.pilot["arrival_time"].iloc[0])
    t1 = float(parts.pilot["arrival_time"].iloc[-1])
    live = pd.concat([running_at(parts.stream, t0), parts.pilot])
    pools = build_pools(parts, live, t0, t1, SIZING_TARGET)

    cycles = []
    max_cycles = min(PILOT_N_SEGMENTS, 1 + PILOT_MAX_RETESTS)
    for k in range(max_cycles):
        if (k + 1) * segment_size > len(parts.pilot):
            break
        cyc = run_cycle(parts, k, forecasts, pools, oracle, segment_size)
        cyc["revision_applied"] = None if k == 0 else "none (retest of unchanged interface on next unused segment)"
        cycles.append(cyc)
        if cyc["passed"]:
            break
    validated = bool(cycles and cycles[-1]["passed"])
    return {
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "frozen_layer12_checksums": frozen_checksums,
        "pools": {kk: {"node_capacity": v[0].tolist(), "n_nodes": v[1]} for kk, v in pools.items()},
        "tolerances": {"T1": PILOT_T1_TOLERANCE, "T2": PILOT_T2_TOLERANCE, "offset": PILOT_RATIO_OFFSET,
                       "transient_fraction": PILOT_TRANSIENT_FRACTION, "min_placements": PILOT_MIN_PLACEMENTS},
        "cycles": cycles,
        "validated": validated,
        "outcome": "validated" if validated else "not validated: forecast-driven variant labelled unvalidated in RQ3",
    }
