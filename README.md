# AI-Driven Digital Twin with Workload Classification and Predictive Traffic Modeling

Implementation of the three-layer digital-twin protocol in
[reports/Hariprasad_Sampatirao_final_Chapter3.pdf](reports/Hariprasad_Sampatirao_final_Chapter3.pdf)
(Hari Prasad Sampatirao, Walsh College), on the Alibaba Cluster Trace GPU v2025
dataset (23,871 instances, 156 applications, ~31 days).

| Layer | RQ | Instrument | Confirmatory decision rule |
|-------|----|-----------|----------------------------|
| 1 | RQ1 – structural recoverability of the CN/HN role | XGBoost on 8 request-time features | H1: Δ_F1 = macroF1(XGBoost) − macroF1(majority-class) — 95% paired moving-block bootstrap CI (10,000 resamples, arrival order); H1(0) rejected if CI excludes 0, H1(a) supported only if CI > 0. The .90 benchmark is descriptive. |
| 2 | RQ2 – forecasting skill | Stacked LSTM (128/64) + iTransformer, RevIN, L1 loss, class-enriched 6-dim input, 12-step look-back | H2a-1: WAPE(m,d) − WAPE(persistence,d) has CI upper bound < 0 for **all 10** model×dimension pairs (intersection-union). H2a-2: Δ_RDMA = WAPE(LSTM) − WAPE(iTransformer), two-tailed CI rule. Wilcoxon (strides 13/26/52) is a sensitivity analysis only. 5% MAPE benchmark is descriptive. |
| 3 | RQ3 – operational efficiency | Fragmentation Gradient Descent (Weng et al., 2023) with a one-step lookahead on Layer 2's forecast, after a pilot | C3-U / C3-L: framework beats Round-Robin, First-Fit-Decreasing **and** Utilization-Threshold on utilization / latency in **all 10** matched runs. No p-values (the runs are overlapping replicates). 18% / 42% / ~12% vs Round-Robin are descriptive references. |

## Protocol, in pipeline order

1. **Integrity checks (Appendix A.5)** — `data.verify_dataset` and `data.verify_partitions`
   halt the pipeline on any mismatch in: record count (23,871), unique IDs, nulls, role values
   and counts (16,485 CN / 7,386 HN), 156 applications, non-finite/negative requests,
   non-positive ratio denominators, time ordering, and the partitions below.
2. **Preparation** — time-zero imputation (7,280 missing creation/scheduled → 0; missing
   deletion → trace end; no record dropped, no request altered), 8 features, chronological
   80/20 split **by arrival** (`creation_time`), MinMax fitted on training only.
3. **Partitions (Table 3)**

   | Partition | Records | Use |
   |---|---|---|
   | Training: fitting portion | Layer 1: all 19,096 (incl. 7,280 imputed). Layer 2: first 16,221 sequences | weights, scaling |
   | Training: validation tail | last 2,863 Layer 2 sequences | early stopping, LR schedule, Layer 3 forecaster choice |
   | Held-out | 4,775 instances, days 23.0–31.0 | RQ1/RQ2 final scoring |
   | Held-out: pilot block | 1,631, days 23–25 | FGD pilot only |
   | Held-out: evaluation block | 3,144, days 25–31 | RQ3 evaluated arrivals |

   "Day 23.0" is the first held-out arrival; days are counted from there. That is what
   reproduces the chapter's 1,631 / 3,144 counts exactly.
4. **Screening** — IQR outlier flags (retained), ADF stationarity, VIF, ACF of paired loss differences.
5. **Layer 1 / RQ1** — confirmatory Δ_F1 test; sensitivity at blocks 13/26/52/104, application-cluster
   and instance-level bootstraps ("robust" only if the decision is unchanged); supporting analyses:
   single-field rule (`gpu_request > 0`), ablation without `gpu_request`/`gpu_cpu_ratio`, retrospective
   run with `run_time_minutes`; PCA + 2-means with and without GPU features; SHAP; 5-seed mean/SD/CV.
6. **Layer 2 / RQ2** — targets are the next instance's request vector; first 12 held-out targets use
   the last 12 training instances as context only. Errors in original units. Block length =
   max(13, 2 × Politis–White truncation lag), capped at 104; robustness at 13–104.
7. **Freeze** — Layer 1 predictions and the Layer 2 forecast are saved to
   `results/frozen_layer12.npz` with a SHA-256 checksum *before* the pilot.
8. **FGD pilot (A.3)** — forecast-FGD vs reactive-FGD on four disjoint 400-instance segments of the
   pilot block, criteria F1 (no over-allocation), F2 (all placed), T1 (mean stranded share ≤ 1.05×),
   T2 (P95 ≤ 1.10×). Logged to `results/pilot_log.json` before RQ3 reads the evaluation block. If it
   fails, the framework is labelled *unvalidated* in RQ3.
9. **Layer 3 / RQ3 (A.4)** — 10 runs (seeds 42–51), each a random 4-day window starting in days
   25–27; instances already running at the window start form the initial cluster state; half-day
   transient; homogeneous HN/CN pools (8 GPUs per HN node, 8× the P95 training request elsewhere)
   sized so P95 concurrent demand is at 90% of capacity (80% and 95% as sensitivity).
   Reactive-FGD is reported as a descriptive ablation.
10. **Sensitivity** — Layer 2 retrained and RQ3 re-run without the 7,280 time-zero-imputed records.

## Project layout

```
src/digital_twin/
  config.py              all protocol constants, with the chapter section each comes from
  data.py                loading, A.5 integrity checks, imputation, features, partitions, scaling
  bootstrap.py           paired moving-block / cluster / instance bootstrap, block-length rule
  screening.py           IQR, ADF, VIF, ACF
  rq1_classification.py  Layer 1 / RQ1
  revin.py               RevIN (numpy + Keras layers)
  rq2_prediction.py      Layer 2 / RQ2
  simulator.py           trace-driven event simulator, policies, A.3 fragmentation share
  pilot_fgd.py           FGD pilot protocol (A.3)
  rq3_scheduling.py      Layer 3 / RQ3 windows, sizing, decision rules
  design_power.py        Appendix A.1 precision and A.2 power simulations
  report.py              plain-text hypothesis summary
  tier_classification.py separate, older 3-tier framework (see below)
scripts/
  run_pipeline.py        full protocol (steps 1-10)
  ch3_rq1_precision.py   Appendix A.1
  rq2_power.py           Appendix A.2, H2a-2 pairwise power
  ch3_rq2_joint_power.py Appendix A.2, H2a-1 joint power
  run_tier_classification.py
notebooks/
  01_chapter3_results.ipynb      RQ1-RQ3, pilot, sensitivity and A.1/A.2 results, read from results/
  02_tier_classification.ipynb   runs the 3-tier framework end to end
tests/                   unit + smoke tests on synthetic data
```

## Setup

The chapter specifies the software versions, and `requirements.txt` pins them exactly
(Python 3.12.7, pandas 2.2.2, NumPy 1.26.4, SciPy 1.13.1, statsmodels 0.14.4,
scikit-learn 1.5.1, matplotlib 3.9.2, seaborn 0.13.2, XGBoost 3.0.3, TensorFlow 2.19.0,
Keras 3.11.0, SHAP 0.48.0).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`results/summary.json` records the versions actually used in each run.

## Dataset

The trace is included at `data/raw/disaggregated_DLRM_trace.csv`
(source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2025).

## Running

```bash
python scripts/run_pipeline.py              # full protocol
python scripts/ch3_rq1_precision.py         # Appendix A.1
python scripts/ch3_rq2_joint_power.py       # Appendix A.2 (H2a-1)
python scripts/rq2_power.py                 # Appendix A.2 (H2a-2)
```

`run_pipeline.py` options: `--epochs N` (default 80, with early stopping), `--seeds` (default 42–46),
`--rq3-seeds` (default 42–51), `--n-boot` (default 10,000), `--skip-rq2` (RQ3 then uses persistence
as a stand-in forecast), `--skip-sensitivity`.

Outputs: `results/summary.json`, `results/summary.txt`, `results/pilot_log.json`,
`results/frozen_layer12.npz`, figures in `figures/`. `notebooks/01_chapter3_results.ipynb`
presents these outputs without retraining, so run the pipeline first. The previous (pre-final-Chapter-3)
methodology's `summary.json` is kept in `results/archive_pre_final_ch3/`.

## Interpretation notes surfaced by the implementation

- **RQ1 is near-deterministic, as the chapter anticipates.** `gpu_request` is 0 for every CN
  and 1 for every HN, so the single-field rule recovers the label exactly. In this trace
  `cpu_request` also separates the roles (CN ≥ 24 cores, HN ≤ 24), so the GPU-feature
  ablation stays near-perfect too.
- **RQ3's utilization metric is almost scheduler-invariant.** Utilization is time-weighted
  allocated GPUs ÷ total HN GPU capacity, and every instance eventually runs. So allocated
  GPUs differ between schedulers only when one makes jobs wait longer, and a scheduler that
  delays jobs *lowers* its own utilization. When little queueing happens, D_U is exactly 0
  in every run, which is a tie, so C3-U ("D_U > 0 in all runs") cannot be met. Under this
  definition C3-U is effectively a test of "queues less than every baseline". Worth stating
  in the limitations or reconsidering in the operational definition.
- **Latency at 90% sizing is often below 1 s for Round-Robin**, which makes the latency
  reduction percentage undefined in the chapter's own terms. The 80% / 95% sizing sensitivity
  runs show how this changes with load.

## Alternate framework: 3-tier classification

`scripts/run_tier_classification.py` re-implements the older 3-tier framework in
`reports/final_project_report.pdf` (originally `project_final.ipynb`, removed from the working
tree but kept in git history at commit 710c578) via `src/digital_twin/tier_classification.py`.
It is separate from the Chapter 3 protocol and keeps its original `scheduled_time` ordering.
`notebooks/02_tier_classification.ipynb` runs it.

Two bugs in the original notebook are fixed: Tier 3's silhouette = 0.9999 was a scaling
artifact (properly standardized: 0.74 at k = 4; unscaled 0.87), and the hand-written cluster-to-label
dictionaries are replaced with a reproducible nearest-archetype assignment that reports
its margin. Tier 2's silhouette curve has no elbow, and Tier 3's AI-paradigm labels have
no supporting feature in this dataset; `--tier3-neutral-labels` uses neutral names.

## Tests

```bash
pytest tests/ -v
```

These run on synthetic data and cover the integrity checks, the bootstrap (checked against
brute force), macro-F1-from-counts (checked against scikit-learn), the block-length rule,
sequence and persistence alignment, RevIN, the A.3 fragmentation formula, capacity
conservation in the simulator, the pilot, and the C3 decision rule.
