"""Trace-driven cluster simulator for Layer 3 (Chapter 3, Appendix A.3-A.4).

Events are processed in time order: a completion releases capacity and rescans the
waiting queue; an arrival is tried at once and, if no node has room, joins the queue;
the run ends when every queued instance has started. Instances are placed whole on one
node of their role's homogeneous pool (HN or CN), across all five request dimensions.

Policies, applied to feasible nodes only:
  Round-Robin            next node in cyclic order
  First-Fit-Decreasing   queue ordered by dominant resource share; first node in fixed order
  Utilization-Threshold  first node staying <= 80% dominant utilization, else least-loaded
  Reactive-FGD           smallest growth in fragmentation share vs the 100 most recent arrivals
  Forecast-FGD           also places Layer 2's forecast of the next arrival on a different
                         node and minimizes the combined fragmentation (the framework)

Fragmentation share (A.3): (1/N) * sum over nodes of
  [largest free/capacity ratio over dimensions] x [share of the 100 most recent arrivals'
  request vectors that do not fit in the node's free vector].
"""
import heapq
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (
    FGD_RECENT_ARRIVALS, GPUS_PER_HN_NODE, NODE_CAPACITY_MULTIPLIER, RESOURCE_COLS,
    SIZING_QUANTILE, SIZING_TARGET, UTIL_THRESHOLD,
)

TOL = 1e-9
GPU = RESOURCE_COLS.index("gpu_request")
POLICIES = ["Round-Robin", "First-Fit-Decreasing", "Utilization-Threshold", "Reactive-FGD", "Forecast-FGD"]


# --- pool sizing ------------------------------------------------------------------------

def node_capacity(train: pd.DataFrame, full: pd.DataFrame, role: str) -> np.ndarray:
    """8 GPUs per HN node (0 for CN); every other dimension 8 x the 95th-percentile
    training request of that role, raised to the largest observed request."""
    tr = train.loc[train["role"] == role, RESOURCE_COLS].to_numpy(dtype=float)
    obs = full.loc[full["role"] == role, RESOURCE_COLS].to_numpy(dtype=float)
    cap = np.maximum(NODE_CAPACITY_MULTIPLIER * np.quantile(tr, 0.95, axis=0), obs.max(axis=0))
    cap[GPU] = GPUS_PER_HN_NODE if role == "HN" else 0.0
    return cap


def time_weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(v[-1]) if len(v) else 0.0
    return float(v[np.searchsorted(cw, q * cw[-1])])


def concurrent_demand_quantile(inst: pd.DataFrame, t0: float, t1: float, q: float = SIZING_QUANTILE) -> np.ndarray:
    """Time-weighted q-quantile over [t0, t1] of concurrent trace demand per dimension,
    with an instance live from its scheduled time to its deletion time."""
    starts = inst["scheduled_time"].to_numpy(dtype=float)
    ends = inst["deletion_time"].to_numpy(dtype=float)
    req = inst[RESOURCE_COLS].to_numpy(dtype=float)
    live = (ends > t0) & (starts < t1)
    starts, ends, req = np.clip(starts[live], t0, t1), np.clip(ends[live], t0, t1), req[live]
    times = np.concatenate([starts, ends])
    deltas = np.vstack([req, -req])
    order = np.argsort(times, kind="stable")
    times, deltas = times[order], deltas[order]
    level = np.cumsum(deltas, axis=0)
    grid = np.append(times, t1)
    dur = np.diff(grid)
    return np.array([time_weighted_quantile(level[:, d], dur, q) for d in range(req.shape[1])]) if len(times) else np.zeros(len(RESOURCE_COLS))


def n_nodes_for(p95_demand: np.ndarray, cap: np.ndarray, target: float = SIZING_TARGET) -> int:
    active = cap > 0
    need = np.ceil(p95_demand[active] / (target * cap[active]))
    return int(max(1, need.max()))


# --- pool state -------------------------------------------------------------------------

@dataclass
class Pool:
    name: str
    cap: np.ndarray
    n: int
    free: np.ndarray = field(init=False)
    n_jobs: np.ndarray = field(init=False)
    recent: deque = field(init=False)
    rr_ptr: int = 0

    def __post_init__(self):
        self.free = np.tile(self.cap, (self.n, 1)).astype(float)
        self.n_jobs = np.zeros(self.n, dtype=int)
        self.recent = deque(maxlen=FGD_RECENT_ARRIVALS)
        self.active = self.cap > 0

    def feasible(self, req: np.ndarray) -> np.ndarray:
        return np.all(self.free + TOL >= req, axis=1)

    def dominant_share(self, req: np.ndarray) -> float:
        return float(np.max(req[self.active] / self.cap[self.active]))

    def dominant_util(self, free: np.ndarray) -> np.ndarray:
        return np.max((self.cap[self.active] - free[:, self.active]) / self.cap[self.active], axis=1)

    def frag_contrib(self, free: np.ndarray) -> np.ndarray:
        """Per-node A.3 contribution for free vectors `free` (k, 5)."""
        free_ratio = np.max(free[:, self.active] / self.cap[self.active], axis=1)
        if not self.recent:
            return np.zeros(len(free))
        R = np.asarray(self.recent)
        fits = np.all(R[None, :, :] <= free[:, None, :] + TOL, axis=2)
        return free_ratio * (1.0 - fits.mean(axis=1))

    def frag_share(self) -> float:
        return float(self.frag_contrib(self.free).sum() / self.n)

    def frag_growth(self, req: np.ndarray, nodes: np.ndarray) -> np.ndarray:
        before = self.frag_contrib(self.free[nodes])
        after = self.frag_contrib(self.free[nodes] - req)
        return (after - before) / self.n


def choose_node(pool: Pool, policy: str, req: np.ndarray, lookahead: np.ndarray | None) -> int | None:
    feas = np.flatnonzero(pool.feasible(req))
    if len(feas) == 0:
        return None
    if policy == "Round-Robin":
        # First feasible node at or after the cyclic pointer.
        after = feas[feas >= pool.rr_ptr]
        node = int(after[0] if len(after) else feas[0])
        pool.rr_ptr = (node + 1) % pool.n
        return node
    if policy == "First-Fit-Decreasing":
        return int(feas[0])
    if policy == "Utilization-Threshold":
        after = pool.dominant_util(pool.free[feas] - req)
        ok = feas[after <= UTIL_THRESHOLD + TOL]
        if len(ok):
            return int(ok[0])
        return int(feas[np.argmin(pool.dominant_util(pool.free[feas]))])
    growth = pool.frag_growth(req, feas)
    if policy == "Reactive-FGD" or lookahead is None:
        return int(feas[np.argmin(growth)])
    if policy == "Forecast-FGD":
        f_feas = np.flatnonzero(pool.feasible(lookahead))
        if len(f_feas) == 0:
            return int(feas[np.argmin(growth)])
        f_growth = np.full(pool.n, np.inf)
        f_growth[f_feas] = pool.frag_growth(lookahead, f_feas)
        # Best forecast placement on a node other than n: best, or second best if n is the best.
        order = np.argsort(f_growth)
        best, second = order[0], (order[1] if pool.n > 1 else order[0])
        f_best = np.where(feas == best, f_growth[second], f_growth[best])
        f_best = np.where(np.isfinite(f_best), f_best, 0.0)
        return int(feas[np.argmin(growth + f_best)])
    raise ValueError(policy)


# --- simulation -------------------------------------------------------------------------

@dataclass
class SimResult:
    policy: str
    latencies: np.ndarray            # evaluated arrivals after the transient (s)
    utilization_pct: float           # time-weighted allocated GPUs / total HN GPU capacity
    active_node_hours: float         # HN pool, transient end -> window end
    n_hn_evaluated: int
    energy_proxy: float | None       # active HN node-hours per 1,000 HN arrivals
    frag_series: list                # (is_segment_arrival, HN frag share) after each HN placement
    over_allocations: int
    never_started: int
    n_nodes: dict
    placement_audit: list = field(default_factory=list)   # filled only when simulate(audit=True)


def simulate(
    policy: str,
    initial: pd.DataFrame,
    arrivals: pd.DataFrame,
    pools_spec: dict[str, tuple[np.ndarray, int]],
    t_start: float,
    t_measure: float,
    t_end: float,
    forecasts: dict | None = None,
    record_frag: bool = False,
    audit: bool = False,
) -> SimResult:
    """Replay one window under `policy`.

    initial   instances running at t_start (placed first, in arrival order; excluded from
              latency and lookahead); they release at their trace deletion time.
    arrivals  evaluated instances arriving in [t_start, t_end), in arrival order.
    forecasts instance_sn -> Layer 2 forecast vector, for Forecast-FGD's one-step lookahead.
    """
    pools = {r: Pool(r, cap, n) for r, (cap, n) in pools_spec.items()}
    req_cols = RESOURCE_COLS
    events: list = []          # (time, kind, seq, job)   kind 0 = completion, 1 = arrival
    seq = 0
    queues = {r: [] for r in pools}
    start_time, placed_on = {}, {}
    over_alloc = 0
    frag_series = []
    placement_audit = []
    queued_at = {}
    job_meta = {}

    arr = arrivals.reset_index(drop=True)
    arr_roles = arr["role"].to_numpy()
    arr_req = arr[req_cols].to_numpy(dtype=float)
    arr_t = arr["arrival_time"].to_numpy(dtype=float)
    arr_svc = arr["service_time"].to_numpy(dtype=float)
    arr_sn = arr["instance_sn"].to_numpy()
    next_arrival_ptr = [0]

    def lookahead_for(role: str, now: float) -> np.ndarray | None:
        if policy != "Forecast-FGD" or forecasts is None:
            return None
        i = next_arrival_ptr[0]
        while i < len(arr_t) and arr_t[i] <= now:
            i += 1
        if i >= len(arr_t):
            return None
        f = forecasts.get(arr_sn[i])
        if f is None:
            return None
        f_role = "HN" if f[GPU] >= 0.5 else "CN"
        return np.clip(f, 0, None) if f_role == role else None

    def place(job_id, role, req, now, release_at, is_eval, allow_lookahead):
        nonlocal seq, over_alloc
        pool = pools[role]
        lookahead = lookahead_for(role, now) if allow_lookahead else None
        node = choose_node(pool, policy, req, lookahead)
        if node is None:
            return False
        if audit:   # choose_node does not change free capacity, so this is the pre-placement state
            frag_before = pool.frag_share()
            available_before = pool.free[node].copy()
            util_before = np.divide(pool.cap - available_before, pool.cap, out=np.zeros_like(pool.cap),
                                    where=pool.cap > 0)
        pool.free[node] -= req
        pool.n_jobs[node] += 1
        if (pool.free[node] < -TOL).any():
            over_alloc += 1
        placed_on[job_id] = (role, node, req)
        start_time[job_id] = now
        if audit:
            record_placement(job_id, role, req, node, now, is_eval, lookahead,
                             available_before, util_before, frag_before)
        heapq.heappush(events, (release_at(now), 0, seq, job_id)); seq += 1
        if record_frag and role == "HN":
            frag_series.append((is_eval, pools["HN"].frag_share()))
        return True

    def record_placement(job_id, role, req, node, now, is_eval, lookahead, available_before, util_before,
                         frag_before):
        pool = pools[role]
        available_after = pool.free[node].copy()
        util_after = np.divide(pool.cap - available_after, pool.cap, out=np.zeros_like(pool.cap), where=pool.cap > 0)
        meta = job_meta.get(job_id, {})
        placement_audit.append({
            "policy": policy, "job_id": str(meta.get("job_id", job_id)),
            "role": role, "arrival_time": meta.get("arrival_time"),
            "placement_time": float(now), "queued": job_id in queued_at,
            "queue_time": queued_at.get(job_id),
            "waiting_time_s": float(now - queued_at[job_id]) if job_id in queued_at else 0.0,
            "is_initial_state": not is_eval,
            **{f"requested_{c}": float(v) for c, v in zip(req_cols, req)},
            "selected_server": f"{role}-{node}",
            **{f"available_before_{c}": float(v) for c, v in zip(req_cols, available_before)},
            **{f"available_after_{c}": float(v) for c, v in zip(req_cols, available_after)},
            **{f"utilization_before_{c}": float(v) for c, v in zip(req_cols, util_before)},
            **{f"utilization_after_{c}": float(v) for c, v in zip(req_cols, util_after)},
            "fragmentation_before": float(frag_before),
            "fragmentation_after": float(pool.frag_share()),
            "forecast_vector": lookahead.tolist() if lookahead is not None else None,
        })

    # Utilization / active-node accounting for the HN pool, piecewise constant.
    hn = pools.get("HN")
    acct = {"t": t_measure, "gpu_s": 0.0, "node_s": 0.0}

    def advance(now):
        if hn is None:
            return
        lo, hi = max(acct["t"], t_measure), min(now, t_end)
        if hi > lo:
            acct["gpu_s"] += (hn.cap[GPU] * hn.n - hn.free[:, GPU].sum()) * (hi - lo)
            acct["node_s"] += (hn.n_jobs > 0).sum() * (hi - lo)
        acct["t"] = max(acct["t"], now)

    # 1. initial state, in arrival order, at t_start.
    init = initial.sort_values("arrival_time", kind="stable")
    for sn, role, req, dele in zip(init["instance_sn"], init["role"], init[req_cols].to_numpy(dtype=float),
                                   init["deletion_time"].to_numpy(dtype=float)):
        key = ("init", sn)
        job_meta[key] = {"job_id": str(sn), "arrival_time": float(t_start)}
        pools[role].recent.append(req)
        remaining = max(dele - t_start, 0.0)
        if not place(key, role, req, t_start, lambda now, r=remaining: now + r, False, False):
            queued_at[key] = float(t_start)
            queues[role].append((key, req, remaining, False))

    # 2. evaluated arrivals.
    for i in range(len(arr)):
        heapq.heappush(events, (arr_t[i], 1, seq, i)); seq += 1

    def rescan(role, now):
        q = queues[role]
        if not q:
            return
        if policy == "First-Fit-Decreasing":
            q.sort(key=lambda j: -pools[role].dominant_share(j[1]))
        max_free = pools[role].free.max(axis=0)
        keep = []
        for job in q:
            key, req, svc, is_eval = job
            if (req > max_free + TOL).any() or not place(key, role, req, now, lambda t, s=svc: t + s, is_eval, not isinstance(key, tuple)):
                keep.append(job)
            else:
                max_free = pools[role].free.max(axis=0)
        queues[role] = keep

    while events:
        now, kind, _, job = heapq.heappop(events)
        advance(now)
        if kind == 0:
            role, node, req = placed_on.pop(job)
            pools[role].free[node] += req
            pools[role].n_jobs[node] -= 1
            rescan(role, now)
        else:
            i = job
            next_arrival_ptr[0] = i + 1
            role, req = arr_roles[i], arr_req[i]
            job_meta[i] = {"job_id": str(arr_sn[i]), "arrival_time": float(arr_t[i])}
            pools[role].recent.append(req)
            # A.4: an arrival is tried at once and, if no node has room, joins the queue.
            if not place(i, role, req, now, lambda t, s=arr_svc[i]: t + s, True, True):
                queued_at[i] = float(now)
                queues[role].append((i, req, arr_svc[i], True))
    advance(t_end)

    # Preserve jobs still waiting at the end of the replay as right-censored queue records.
    for role, q in (queues.items() if audit else ()):
        for key, req, svc, is_eval in q:
            meta = job_meta.get(key, {})
            queued = key in queued_at
            placement_audit.append({
                "policy": policy, "job_id": str(meta.get("job_id", key)),
                "role": role, "arrival_time": meta.get("arrival_time"),
                "placement_time": None, "queued": queued, "queue_time": queued_at.get(key),
                "waiting_time_s": float(t_end - queued_at[key]) if queued else None,
                "waiting_right_censored_at_window_end": True,
                "is_initial_state": not is_eval,
                **{f"requested_{c}": float(v) for c, v in zip(req_cols, req)},
                "selected_server": None,
            })
    never_started = int(sum(1 for i in range(len(arr)) if i not in start_time))
    meas = (arr_t >= t_measure) & (arr_t < t_end)
    lat = np.array([start_time[i] - arr_t[i] for i in np.flatnonzero(meas) if i in start_time])
    n_hn = int(((arr_roles == "HN") & meas).sum())
    span = max(t_end - t_measure, 1e-9)
    util = (acct["gpu_s"] / (hn.cap[GPU] * hn.n * span) * 100) if hn is not None else float("nan")
    node_h = acct["node_s"] / 3600
    return SimResult(
        policy=policy, latencies=lat, utilization_pct=float(util), active_node_hours=float(node_h),
        n_hn_evaluated=n_hn, energy_proxy=(node_h / n_hn * 1000) if n_hn else None,
        frag_series=frag_series, over_allocations=over_alloc, never_started=never_started,
        n_nodes={r: p.n for r, p in pools.items()}, placement_audit=placement_audit,
    )
