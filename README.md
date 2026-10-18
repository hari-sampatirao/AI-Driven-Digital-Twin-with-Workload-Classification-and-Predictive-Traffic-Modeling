# AI-Driven Digital Twin with Workload Classification and Predictive Traffic Modeling

Implementation of the three-layer digital-twin architecture from the dissertation
(Hari Prasad Sampatirao, Walsh College), validated on the Alibaba Cluster Trace GPU
v2025 dataset (23,871 production job instances). 

| Layer | RQ | Method | Target |
|-------|----|--------|--------|
| 1 | RQ1 | XGBoost on 9 engineered features, classifying CN vs. HN instances (PCA+K-Means used as an unsupervised validation check, not as the training label) | Macro F1 > 0.90 |
| 2 | RQ2 | Stacked LSTM + iTransformer, class-enriched 6-dim input (5 resource fields + Layer 1's predicted class), RevIN-normalized, 5-seed replication | MAPE < 5% on all 5 resource dims |
| 3 | RQ3 | Fragmentation Gradient Descent (Weng et al., 2023) scheduler driven by Layer 2's forecasts, vs. Round-Robin / First-Fit-Decreasing / Utilization-Threshold, 5-seed Wilcoxon with Bonferroni correction | >=18% utilization gain, >=42% latency reduction, ~12% energy reduction |

All three layers share one chronological 80/20 train/test split (sorted by
`scheduled_time`) to prevent look-ahead bias, and the ~30.5% of instances missing
`creation_time`/`scheduled_time` are time-zero imputed rather than dropped, per
Chapter 3's protocol.

## Results, notebooks, and findings report

- **[reports/findings_report.md](reports/findings_report.md)** — the write-up: methodology,
  results tables, embedded figures, and limitations discussion for both frameworks
  below, ready to paste into or attach to the dissertation.
- **[notebooks/dissertation_rq1_rq3_results.ipynb](notebooks/dissertation_rq1_rq3_results.ipynb)** —
  executable notebook (real captured output + figures) for the RQ1-RQ3 architecture.
- **[notebooks/tier_classification_results.ipynb](notebooks/tier_classification_results.ipynb)** —
  same, for the 3-tier classification framework below.

## Project layout

```
digital_twin/
├── data/raw/                    # drop disaggregated_DLRM_trace.csv here (gitignored)
├── figures/                     # generated plots (gitignored)
├── results/                     # generated summary.json (gitignored)
├── notebooks/                   # AI_Digital_Twin_Complete.ipynb, project_final.ipynb (reference)
├── reports/                     # dissertation chapters + capstone report (PDF)
├── src/digital_twin/
│   ├── config.py                # paths, constants, feature lists, seeds
│   ├── data.py                  # loading, time-zero imputation, feature engineering, chronological split
│   ├── eda.py                   # exploratory plots
│   ├── revin.py                 # Reversible Instance Normalization (Kim et al., 2021)
│   ├── rq1_classification.py    # Layer 1: XGBoost CN/HN classifier + SHAP + PCA/K-Means check
│   ├── rq2_prediction.py        # Layer 2: LSTM + iTransformer, 5-seed, RevIN, class-enriched input
│   ├── rq3_scheduling.py        # Layer 3: Fragmentation Gradient Descent + 3 baselines
│   └── report.py                # final hypothesis summary
├── scripts/run_pipeline.py      # CLI entrypoint wiring Layer 1 -> 2 -> 3
└── tests/                       # unit + smoke tests on synthetic data
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Note: `xgboost` is pinned to `<3.0` — SHAP's `TreeExplainer` cannot yet parse the
model serialization format XGBoost 3.x uses for `base_score`.

## Dataset

Place the Alibaba Cluster Trace GPU v2025 file at:

```
data/raw/disaggregated_DLRM_trace.csv
```

Source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2025

## Running the full pipeline

```bash
python scripts/run_pipeline.py
```

Options:
- `--data-path PATH` — override the input CSV location
- `--epochs N` — RQ2 LSTM/iTransformer training epochs per seed (default 80)
- `--seeds N [N ...]` — override the 5-seed replication list (default 42 43 44 45 46)
- `--skip-rq2` — skip the slow deep-learning training step (trains 2 models x 5 seeds)

Results are written to `results/summary.json`; figures to `figures/`.

## Known limitation: RQ3's Bonferroni-corrected Wilcoxon test

RQ3's design (Chapter 3, Table 2) runs 5 seeds and compares the framework against
each baseline via a one-sided Wilcoxon signed-rank test on those 5 paired
seed-level means, Bonferroni-corrected across 3 baselines (alpha = 0.05/3 = 0.0167).
With only 5 paired samples, the smallest p-value a one-sided Wilcoxon signed-rank
test can ever produce is 1/32 = 0.03125 — which is mathematically larger than
0.0167 regardless of effect size. So this exact test, at n=5, can never reach the
Bonferroni-corrected significance threshold, even when the framework wins all 5
seeds outright (as it does on the real dataset: Cohen's d in the hundreds). The
utilization/latency/energy percentage targets are met comfortably; only the
strict significance test is structurally unable to pass at this sample size. This
is worth flagging in the dissertation's limitations discussion rather than
something to patch in code — it's a discreteness property of the specified
non-parametric test at n=5, not a modeling shortfall.

## Alternate framework: 3-tier classification (project_final.ipynb)

`scripts/run_tier_classification.py` re-implements the older, all-classification
3-tier framework described in `reports/final_project_report.pdf` (Tier 1: rule-based
batch/ai/ai-long/online + RF/XGBoost; Tier 2: K-Means lifecycle phase + XGBoost; Tier
3: K-Means workload category + classifier), via `src/digital_twin/tier_classification.py`.
This is a separate, older deliverable from the Chapter 3 architecture above — run it
with:

```bash
python scripts/run_tier_classification.py
```

Two real bugs in the original notebook were fixed here, confirmed on the real dataset:

- **Tier 3's reported silhouette=0.9999 was a scaling artifact.** The notebook computes
  a standardized feature matrix but then runs K-Means/silhouette on the *unscaled*
  features, so `memory_request`/`disk_request` (scale: hundreds) dominate the distance
  metric over the 0-1 ratio features. Re-running properly standardized gives
  silhouette=0.53 at k=5, not 0.9988 (which is what you get if you deliberately
  reproduce the original's unscaled method — both are printed by the script so you can
  compare directly).
- **The manual "eyeball the centroid table" cluster-to-label dictionaries (Tier 2 and
  Tier 3) are replaced with a reproducible nearest-archetype assignment** built from
  data-driven percentile anchors, with the assignment margin reported so ambiguous
  cases are visible rather than silently accepted.

What this reveals: Tier 2's silhouette curve climbs monotonically from k=2 to k=14
with no elbow (0.46 -> 0.57) — there is no natural "5 lifecycle phases" structure at
low k, and on the real data 7 of 14 clusters land within 10% of their second-nearest
archetype, with no cluster mapping to "Deployment" at all. **Tier 3's AI-paradigm
labels (Generative/Agentic/Deep Learning/ML/Non-AI) have no supporting feature in this
dataset** (no token counts, tool-call telemetry, or model-architecture signal) — the
clusters mostly separate on `disk_request`/`memory_request` magnitude among GPU-present
jobs. `run_tier3()` returns a `label_validity_warning` making this explicit, and
`--tier3-neutral-labels` runs with plain `Category_0..4` names instead of the
speculative AI-paradigm ones.

## Tests

Tests run against synthetic data (no real dataset required) and validate the
data pipeline plus a smoke run of each research question:

```bash
pytest tests/ -v
```
