# RQ3 placement audit: implementation and results

Notes for reviewing branch `feature/rq3-placement-audit`. They respond to the recommendation
to add "a reproducible run-level placement audit" comparing Reactive-FGD and Forecast-FGD job by job.

**Status: implemented, run on the real trace, and validated.** The audit files are committed under
`results/placement_audit/`.

## 1. What was requested and where it is

| Requested field | Audit column(s), suffixed `_reactive` / `_forecast` |
|---|---|
| Job identifier, arrival time | `job_id`, `arrival_time`, `role` |
| Requested CPU, GPU, memory, disk, RDMA | `requested_{cpu,gpu,rdma,memory,disk}_request` |
| Selected server | `selected_server` (e.g. `HN-212`) |
| Available capacity before placement | `available_before_*` (on the selected server, all five resources) |
| Whether the job queued, actual wait | `queued`, `queue_time`, `placement_time`, `waiting_time_s` |
| Resulting utilisation | `available_after_*`, `utilization_before_*`, `utilization_after_*` (selected server) |
| Fragmentation | `fragmentation_before`, `fragmentation_after` (Appendix A.3 pool fragmentation share) |
| Reactive-FGD vs Forecast-FGD decision | one row per job with both policies' columns, plus `same_server`, `same_queue_status`, `waiting_time_delta_forecast_minus_reactive_s` |
| Forecast used by Forecast-FGD | `forecast_vector_forecast` (empty when the forecast is not used, see §4) |
| Jobs still waiting at window end | `waiting_right_censored_at_window_end` |

Each row also has `run_seed`, `window_start`, `window_end`, `is_initial_state`.

## 2. Code changes

- `src/digital_twin/simulator.py`: `simulate(..., audit=False)`. When `audit=True`, each successful
  placement appends one record, and each job still queued at window end appends a right-censored
  record. The placement logic (`choose_node`) is unchanged, and so is the state it reads.
- `scripts/export_rq3_placement_audit.py`: verifies the SHA-256 of `results/frozen_layer12.npz`
  against `summary.json`, rebuilds each RQ3 window (seeds 42–51) with the same initial state,
  arrivals and pool sizing used in RQ3, runs both FGD variants with `audit=True`, and joins the
  two records one-to-one on `job_id`.
- `scripts/summarize_rq3_placement_audit.py`: per-run summary, plus the reproduction check in §3.
- `tests/test_rq3.py`: `test_placement_audit_is_complete_and_does_not_change_results`.

Changes made after the branch's first three commits (commit `08f5de3` and the commit after it):
1. The audit is opt-in. Previously it ran in every RQ3 simulation, which slowed the main pipeline.
2. Pre-placement capacity and fragmentation are now computed only once a server has been chosen.
   Previously they were computed on every placement attempt, including each failed retry of a
   queued job. The values recorded are identical, because `choose_node` does not change capacity.
3. Output goes to `results/placement_audit/` regardless of the working directory, as gzipped CSV
   (the uncompressed files were 145 MB in total).

## 3. Validation

- **Results unchanged.** Re-running the pilot and RQ3 on this branch from the frozen forecast
  reproduces `results/summary.json` exactly: every RQ3 run, mean, CI, sensitivity result and pilot
  value (all but the pilot's timestamp).
- **The audit reproduces RQ3.** For every run and both policies, the mean `waiting_time_s` of the
  measured arrivals (those after the half-day transient) equals the RQ3 latency in `summary.json`
  exactly. `summarize_rq3_placement_audit.py` exits with an error if this ever fails.
- **Internal consistency.** Every job appears exactly once (placed or right-censored), no server's
  remaining capacity goes negative, and the capacity used equals the request.
- 35 tests pass, using the pinned Chapter 3 package versions.

## 4. What the audit shows

Measured arrivals, 10 runs (14,691 arrivals in total). Per-run values are in
`results/placement_audit/audit_summary_by_seed.csv`.

| Seed | Mean wait, Reactive (s) | Mean wait, Forecast (s) | Same server | Jobs queued R / F | Forecast waits less / more |
|---|---|---|---|---|---|
| 42 | 13.89 | 15.65 | 45.7% | 8 / 9 | 0 / 3 |
| 43 | 9.58 | 8.14 | 51.4% | 9 / 8 | 2 / 1 |
| 44 | 81.60 | 38.18 | 36.3% | 27 / 25 | 15 / 2 |
| 45 | 16.85 | 7.58 | 45.7% | 11 / 7 | 7 / 0 |
| 46 | 16.08 | 11.59 | 45.9% | 8 / 7 | 3 / 1 |
| 47 | 8.53 | 35.50 | 45.9% | 8 / 13 | 1 / 9 |
| 48 | 21.18 | 18.40 | 37.6% | 13 / 12 | 3 / 5 |
| 49 | 21.76 | 17.87 | 37.8% | 14 / 14 | 4 / 3 |
| 50 | 13.52 | 14.31 | 43.1% | 9 / 8 | 2 / 1 |
| 51 | 12.18 | 12.41 | 38.0% | 7 / 6 | 2 / 2 |

Findings:

1. **The lookahead changes most placements, but almost never changes waiting.** The two
   policies diverge within the first 0–21 arrivals of every run. Only 36–51% of measured arrivals
   land on the same server. Yet 99.55% of arrivals (14,625 of 14,691) wait exactly as long under
   both policies, almost always zero.
2. **The latency difference comes from a handful of queued jobs.** Only 114 (Reactive) and
   109 (Forecast) measured arrivals queue at all, across all 10 runs. Forecast-FGD waits less for
   39 jobs and more for 27. A few jobs set each run's mean. In seed 44, 15 jobs with shorter
   waits cut the mean from 81.6 s to 38.2 s. In seed 47, 9 jobs with longer waits raise it from
   8.5 s to 35.5 s. This is why Forecast-FGD has the lower mean latency in 6 of 10 runs, as
   reported for RQ3.
3. **Fragmentation is essentially the same.** The mean HN fragmentation share after placement
   differs by at most 0.0021 between policies in any run (it is slightly higher under
   Forecast-FGD in 9 of 10 runs). The lookahead does not reduce stranded capacity measurably in
   this trace.
4. **The forecast is used for 92–99% of arrivals.** Forecast-FGD uses the next-arrival forecast
   only when its predicted role (HN if the forecast GPU ≥ 0.5) matches the current job's pool. For
   the remaining arrivals it behaves exactly like Reactive-FGD, and `forecast_vector_forecast` is
   empty.
5. **No over-allocation, no job left waiting at window end** (zero right-censored records).

**For Chapter 4.** The audit supports the existing RQ3 conclusions and adds the mechanism: the
lookahead redistributes jobs across servers, but at 90% sizing this rarely affects whether a job
can start. So utilisation is identical across policies, and latency differences come from a small
number of contention episodes, with no consistent direction. It explains the RQ3 results; it does
not change any decision.

## 5. Caveats

- Both policies replay from the same initial state and arrivals, but once their first decisions
  differ their cluster states differ. Later rows compare decisions under different evolving
  states, so a per-job difference is not the effect of one decision in isolation. This divergence
  is part of the scheduling effect being measured.
- Initial-state jobs (instances already running at the window start, `is_initial_state = True`)
  are placed by each policy at the window start. They are included for completeness but are not
  evaluated arrivals. The summaries above use measured arrivals only.
- `available_before_*` / `utilization_*` describe the selected server only, not the whole pool.
  The pool-level view is `fragmentation_before` / `fragmentation_after`.

## 6. How to reproduce

Requires the trace at `data/raw/disaggregated_DLRM_trace.csv` and the committed
`results/frozen_layer12.npz` and `results/summary.json`. The audit takes about 7 minutes; the
summary takes under a minute.

```bash
git checkout feature/rq3-placement-audit
pip install -r requirements.txt           # pinned Chapter 3 versions
python scripts/export_rq3_placement_audit.py            # all 10 seeds
python scripts/export_rq3_placement_audit.py --seeds 42 43   # quick check
python scripts/summarize_rq3_placement_audit.py
pytest tests -q
```
