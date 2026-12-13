#!/usr/bin/env python3
"""Summarise results/placement_audit (written by export_rq3_placement_audit.py) per RQ3 run.

Checks that each run's mean waiting time in the audit equals the RQ3 latency recorded in
results/summary.json, then writes results/placement_audit/audit_summary_by_seed.csv.
Measured arrivals are those after the half-day transient, as in RQ3.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digital_twin.config import RQ3_TRANSIENT_DAYS
from digital_twin import data
summ = json.load(open(ROOT / "results/summary.json"))
runs = {r["seed"]: r for r in summ["rq3"]["runs"]}
day = data.make_partitions(data.load_and_prepare()).day_seconds
rows = []
for seed in [r["seed"] for r in summ["rq3"]["runs"]]:
    p = pd.read_csv(ROOT / f"results/placement_audit/rq3_paired_placement_audit_seed_{seed}.csv.gz", low_memory=False)
    ev = p[(p["is_initial_state_reactive"] == False) | (p["is_initial_state_forecast"] == False)].copy()
    ev = ev.sort_values("arrival_time_reactive")
    measure = p["window_start_reactive"].iloc[0] + RQ3_TRANSIENT_DAYS * day
    m = ev[ev["arrival_time_reactive"] >= measure]
    hn = m[m["role_reactive"] == "HN"]
    diff = ev["selected_server_reactive"].ne(ev["selected_server_forecast"]).to_numpy()
    first = int(np.argmax(diff)) if diff.any() else None
    fc_avail = m["forecast_vector_forecast"].notna().mean()
    d = m["waiting_time_delta_forecast_minus_reactive_s"].dropna()
    rec = {
        "seed": seed,
        "evaluated_arrivals": len(ev), "measured_arrivals": len(m),
        "audit_mean_wait_reactive_s": m["waiting_time_s_reactive"].mean(),
        "rq3_latency_reactive_s": runs[seed]["schedulers"]["Reactive-FGD"]["latency_s"],
        "audit_mean_wait_forecast_s": m["waiting_time_s_forecast"].mean(),
        "rq3_latency_forecast_s": runs[seed]["schedulers"]["Forecast-FGD"]["latency_s"],
        "share_same_server_measured": m["same_server"].mean(),
        "first_divergent_arrival_index": first,
        "queued_reactive": int(m["queued_reactive"].sum()), "queued_forecast": int(m["queued_forecast"].sum()),
        "jobs_forecast_waits_less": int((d < -1e-9).sum()), "jobs_forecast_waits_more": int((d > 1e-9).sum()),
        "jobs_equal_wait": int((d.abs() <= 1e-9).sum()),
        "forecast_vector_available_share": fc_avail,
        "hn_mean_frag_after_reactive": hn["fragmentation_after_reactive"].mean(),
        "hn_mean_frag_after_forecast": hn["fragmentation_after_forecast"].mean(),
        "right_censored_reactive": int(p.get("waiting_right_censored_at_window_end_reactive", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
        "right_censored_forecast": int(p.get("waiting_right_censored_at_window_end_forecast", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
        "over_allocation_check": bool(((p.filter(like="available_after_") < -1e-6).sum().sum()) == 0),
    }
    rows.append(rec)
df = pd.DataFrame(rows).set_index("seed")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.T.to_string())
df["match_r"] = np.isclose(df.audit_mean_wait_reactive_s, df.rq3_latency_reactive_s)
df["match_f"] = np.isclose(df.audit_mean_wait_forecast_s, df.rq3_latency_forecast_s)
print("\naudit waits reproduce RQ3 latencies:", bool(df.match_r.all() and df.match_f.all()))
df.reset_index().to_csv(ROOT / "results/placement_audit/audit_summary_by_seed.csv", index=False)
if not (df.match_r.all() and df.match_f.all()):
    sys.exit("Audit does not reproduce the RQ3 latencies in summary.json.")
