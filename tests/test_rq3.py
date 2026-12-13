from pathlib import Path

import numpy as np
import pandas as pd

from digital_twin import pilot_fgd, rq3_scheduling
from digital_twin.config import RESOURCE_COLS
from digital_twin.simulator import POLICIES, Pool, choose_node, simulate


def _forecasts(parts):
    raw = parts.stream[RESOURCE_COLS].to_numpy(dtype=float)
    return {sn: raw[len(parts.train) + i - 1] for i, sn in enumerate(parts.heldout["instance_sn"])}


def test_fragmentation_share_formula():
    pool = Pool("HN", np.array([8.0, 8.0, 8.0, 8.0, 8.0]), 2)
    pool.free[0] = [2, 2, 2, 2, 2]                 # 25% free, cannot host a 4-unit job
    for _ in range(4):
        pool.recent.append(np.full(5, 4.0))
    # node 0: 0.25 x 1.0 (no recent request fits); node 1: 1.0 x 0 (all fit) -> share 0.125
    assert np.isclose(pool.frag_share(), 0.125)


def test_policies_choose_feasible_nodes_only():
    pool = Pool("HN", np.full(5, 8.0), 3)
    pool.free[0] = 0.0
    for policy in POLICIES:
        node = choose_node(pool, policy, np.ones(5), lookahead=np.ones(5))
        assert node in (1, 2)
    assert choose_node(pool, "Reactive-FGD", np.full(5, 9.0), None) is None


def _toy_jobs(n, t0, rng, role="HN"):
    return pd.DataFrame({
        "instance_sn": [f"{role}{t0}-{i}" for i in range(n)], "role": role,
        "arrival_time": t0 + np.sort(rng.uniform(0, 1000, n)), "service_time": rng.uniform(50, 400, n),
        "deletion_time": t0 + 5000.0, "cpu_request": rng.integers(1, 4, n).astype(float),
        "gpu_request": 1.0, "rdma_request": 1.0, "memory_request": 1.0, "disk_request": 1.0,
    })


def test_simulate_conserves_capacity_and_starts_everything():
    rng = np.random.default_rng(0)
    arrivals = _toy_jobs(120, 0.0, rng)
    init = _toy_jobs(5, -100.0, rng)
    pools = {"HN": (np.array([16.0, 8.0, 16.0, 16.0, 16.0]), 4)}
    for policy in POLICIES:
        r = simulate(policy, init, arrivals, pools, 0.0, 100.0, 1000.0, forecasts={}, record_frag=True)
        assert r.over_allocations == 0 and r.never_started == 0
        assert (r.latencies >= 0).all()
        assert 0 <= r.utilization_pct <= 100


def test_rq3_and_pilot_on_synthetic(synthetic_parts, tmp_path: Path):
    fc = _forecasts(synthetic_parts)
    out = rq3_scheduling.run(synthetic_parts, fc, output_dir=tmp_path, seeds=[42, 43, 44],
                             sizing_sensitivity=[0.8], n_boot=200, verbose=False)
    assert out["n_runs"] == 3
    assert set(out["paired_differences"]) == set(rq3_scheduling.RQ3_BASELINES)
    for b, v in out["paired_differences"].items():
        n = v["D_U"]["runs_favor_framework"] + v["D_U"]["runs_favor_baseline"] + v["D_U"]["runs_tied"]
        assert n == 3
    met = all(v["D_U"]["runs_favor_framework"] == 3 for v in out["paired_differences"].values())
    assert out["C3_U"]["met"] == met
    keys = set(out["paired_differences"]["Round-Robin"]["D_U"])
    assert not keys & {"p", "p_value", "pvalue", "significant"}                    # no significance testing
    assert "sizing_0.80" in out["sensitivity"]
    assert (tmp_path / "rq3_scheduling_comparison.png").exists()

    log = pilot_fgd.run_pilot(synthetic_parts, fc, {"sha256": "x"}, segment_size=10)
    assert 1 <= len(log["cycles"]) <= 4
    assert log["validated"] == log["cycles"][-1]["passed"]


def test_pilot_requires_frozen_layers(synthetic_parts):
    import pytest
    with pytest.raises(RuntimeError):
        pilot_fgd.run_pilot(synthetic_parts, {}, {})


def test_decision_rule_requires_every_run():
    def run(u_fw, u_b):
        sched = {s: {"utilization_pct": u_b, "latency_s": 10.0, "energy_proxy": 1.0} for s in rq3_scheduling.SCHEDULERS}
        sched[rq3_scheduling.FRAMEWORK] = {"utilization_pct": u_fw, "latency_s": 5.0, "energy_proxy": 0.9}
        return {"schedulers": sched}
    d = rq3_scheduling.decide([run(60, 50)] * 9 + [run(50, 50)], n_boot=100)   # one tie
    assert d["C3_U"]["met"] is False and d["C3_U"]["contradicted"] is False
    assert d["C3_L"]["met"] is True
    # Floating-point noise around zero is a tie, never a baseline win.
    d = rq3_scheduling.decide([run(50.0, 50.0 + 1e-14)] * 10, n_boot=100)
    assert d["paired_differences"]["Round-Robin"]["D_U"]["runs_tied"] == 10
    assert d["C3_U"]["contradicted"] is False


def test_placement_audit_is_complete_and_does_not_change_results():
    rng = np.random.default_rng(1)
    arrivals = _toy_jobs(150, 0.0, rng)
    init = _toy_jobs(5, -100.0, rng)
    pools = {"HN": (np.array([16.0, 8.0, 16.0, 16.0, 16.0]), 3)}
    fc = {sn: np.ones(5) for sn in arrivals["instance_sn"]}
    for policy in ("Reactive-FGD", "Forecast-FGD"):
        kw = dict(forecasts=fc if policy == "Forecast-FGD" else None)
        plain = simulate(policy, init, arrivals, pools, 0.0, 100.0, 1000.0, **kw)
        audited = simulate(policy, init, arrivals, pools, 0.0, 100.0, 1000.0, audit=True, **kw)
        assert plain.placement_audit == []
        np.testing.assert_array_equal(plain.latencies, audited.latencies)
        assert plain.utilization_pct == audited.utilization_pct
        rows = pd.DataFrame(audited.placement_audit)
        assert rows["job_id"].is_unique
        assert len(rows) == len(init) + len(arrivals)          # every job: placed or right-censored
        placed = rows[rows["selected_server"].notna()]
        assert (placed["waiting_time_s"] >= 0).all()
        assert ((placed["available_before_gpu_request"] - placed["available_after_gpu_request"])
                .round(9) == placed["requested_gpu_request"]).all()
        assert not placed.loc[~placed["queued"], "waiting_time_s"].any()
