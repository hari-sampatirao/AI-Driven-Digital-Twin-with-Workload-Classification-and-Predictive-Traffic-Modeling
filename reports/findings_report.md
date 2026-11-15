# AI-Driven Digital Twin with Workload Classification and Predictive Traffic Modeling
## Findings Report

**Author:** Hari Prasad Sampatirao, Walsh College
**Protocol:** `reports/Hariprasad_Sampatirao_final_Chapter3.pdf` (final Chapter 3)
**Dataset:** Alibaba Cluster Trace GPU v2025 (23,871 instances, 156 applications, ~31 days)
**Code:** `src/digital_twin/`; entry points `scripts/run_pipeline.py`, `scripts/rerun_rq3.py`, `scripts/run_tier_classification.py`
**Raw results:** `results/summary.json`, `results/summary.txt`, `results/pilot_log.json`, `results/design_*.json`
**Software:** Python 3.12.3; the package versions pinned in Chapter 3 (pandas 2.2.2, NumPy 1.26.4, SciPy 1.13.1, statsmodels 0.14.4, scikit-learn 1.5.1, matplotlib 3.9.2, seaborn 0.13.2, XGBoost 3.0.3, TensorFlow 2.19.0, Keras 3.11.0, SHAP 0.48.0). Chapter 3 specifies Python 3.12.7; the patch-level difference does not affect any library used.

The report has two parts:

1. **The dissertation protocol** (final Chapter 3): XGBoost role recoverability (RQ1), LSTM/iTransformer forecasting skill (RQ2), and forecast-driven Fragmentation Gradient Descent scheduling (RQ3), with every decision rule applied as Chapter 3 pre-specifies it.
2. **The three-tier classification framework** from the earlier capstone (`final_project_report.pdf`). It is a separate deliverable and unaffected by the Chapter 3 revision except where noted.

All results below come from one full run of the protocol. The decision rules were fixed in code before the run and none was changed after seeing results. The one post-run code change (a floating-point tie tolerance in the RQ3 run-counting, described in RQ3) only affects whether exact-zero differences count as ties. It was applied by re-running Layer 3 alone from the frozen, checksum-verified Layer 1–2 forecast.

---

## Part 1 — Dissertation Protocol (RQ1 → RQ2 → RQ3)

### 1.1 Data integrity and partitions

Every Appendix A.5 check passed on the public trace, so no record was corrected or excluded:

| Check | Expected (Chapter 3) | Observed |
|---|---|---|
| Records / unique IDs | 23,871 | 23,871 / 23,871 |
| Role counts (CN / HN) | 16,485 / 7,386 | 16,485 / 7,386 |
| Applications | 156 | 156 |
| Time-zero-imputed records (all in training) | 7,280 | 7,280 (0 in held-out) |
| Training / held-out | 19,096 / 4,775 | 19,096 / 4,775 |
| Pilot block / evaluation block | 1,631 / 3,144 | 1,631 / 3,144 |
| Held-out HN share; right-censored held-out departures | 28.6%; 33% | 28.6%; 33.3% |

The partition is chronological by arrival (`creation_time`). "Day 23.0" in Chapter 3 corresponds to the first held-out arrival, and the pilot and evaluation blocks are counted in days from that point. That is the definition that reproduces the chapter's 1,631 / 3,144 counts exactly. Counting from the trace's absolute day boundary gives 1,627 / 3,148.

### 1.2 Preliminary screening

- **Stationarity:** Augmented Dickey–Fuller rejects a unit root for every resource series in training (all p < 10⁻²⁰). RevIN was applied anyway, as planned, to handle local level shifts between look-back windows.
- **Redundancy (VIF):** high for `memory_request` (52.3) and `cpu_request` (50.0), moderate for `memory_disk_ratio` (18.3), and below 7 for the rest. This is descriptive. Tree ensembles are insensitive to collinearity, but SHAP credit among the correlated request fields should be read with that in mind.
- **Outliers (IQR rule):** flagged shares range from 0% (`gpu_request`) to 19.0% (`cpu_memory_ratio`) and 9.6% (`rdma_request`). All were retained as plausible production workloads.
- **Serial dependence (RQ2):** ACFs of the paired loss differences are in `figures/screening_loss_difference_acf.png`. They feed the block-length rule below.

![ACF of RQ2 paired loss differences](../figures/screening_loss_difference_acf.png)

### 1.3 RQ1 — Structural recoverability of the CN/HN role

**Design.** XGBoost on the 8 request-time features (5 request fields plus `gpu_cpu_ratio`, `cpu_memory_ratio`, `memory_disk_ratio`), trained on the 19,096 training instances with `scale_pos_weight`, scored on the 4,775 held-out instances. H1 compares macro F1 with the training-majority rule (all CN) using a 95% paired moving-block bootstrap (10,000 resamples, arrival order). The block length is max(13, 2 × correlogram truncation lag) capped at 104. Here the lag was 64, so the cap applies: **L = 104**.

| Quantity | Value |
|---|---|
| XGBoost macro F1 | **0.9997** (1 of 4,775 misclassified: one HN predicted CN) |
| Majority-class reference macro F1 | 0.4165 |
| **Δ_F1 [95% CI]** | **0.5833 [0.5656, 0.6022]** |
| ROC-AUC | 1.0000 |
| 5-seed macro F1 (mean / SD / CV) | 0.9997 / 0.0000 / 0.00% |

**Decision: H1(0) rejected; the CI lies entirely above zero, so H1(a) is supported.** The decision is **robust**: it is unchanged under every pre-specified sensitivity scheme.

| Resampling scheme | 95% CI for Δ_F1 |
|---|---|
| Moving blocks, L = 13 / 26 / 52 / 104 | [0.573, 0.594] / [0.571, 0.596] / [0.568, 0.600] / [0.566, 0.602] |
| Application-cluster bootstrap | [0.561, 0.613] |
| Instance-level (ignores dependence; reference only) | [0.579, 0.588] |

The .90 benchmark (Jeon et al., 2019; Ye et al., 2024) is exceeded, but as Chapter 3 specifies, this is descriptive and not a second test.

**Supporting analyses (descriptive, same bootstrap).**

| Analysis | Macro F1 | Δ_F1 vs majority [95% CI] |
|---|---|---|
| Single-field rule `gpu_request > 0 → HN` | **1.0000** | 0.5835 [0.5658, 0.6024] |
| Ablation without `gpu_request`, `gpu_cpu_ratio` | 0.9997 | 0.5833 [0.5656, 0.6022] |
| Retrospective, adding `run_time_minutes` | 0.9997 | 0.5833 [0.5656, 0.6022] |

**Interpretation.** As Chapter 3 anticipates, the role is recoverable from a single field: the rule `gpu_request > 0` scores a perfect 1.0, and XGBoost agrees with it on 99.98% of held-out instances. The ablation adds something the chapter did not anticipate. **The role stays recoverable without either GPU field**, because `cpu_request` alone separates the roles in this trace (CN 24–192 cores, HN 2–24 cores, overlapping only at exactly 24). So the claim RQ1 supports is structural recoverability of a scheduler convention, with several redundant request-time signals, not independent workload understanding. Adding the post-outcome `run_time_minutes` changes nothing, so the primary result does not depend on information unavailable at request time.

**Construct-validity evidence.**

- *SHAP:* `cpu_request` (mean |SHAP| 7.43) > `gpu_request` (1.53) > `gpu_cpu_ratio` (0.37). The other five features receive zero attribution because the fitted trees never split on them. Two of the three expected drivers (`gpu_request`, `gpu_cpu_ratio`) are in the top 3; `rdma_request` is not used at all. RDMA intensity therefore does not mark the CN/HN boundary in this trace, contrary to the Chapter 2 expectation.
- *Unsupervised cross-check (PCA + 2-means, training data):* with all 8 features the clusters reproduce the role exactly (ARI = 1.00, silhouette 0.54). Without the GPU features, separation drops sharply (ARI = 0.22, agreement 73.4%, silhouette 0.35). Even though `cpu_request` still separates the roles for a supervised model, unsupervised feature-space structure without the GPU features does not. This is consistent with the chapter's caveat that the features encode the label.

![RQ1 confusion matrix](../figures/rq1_confusion_matrix.png)
![RQ1 PCA projection, with and without GPU features](../figures/rq1_pca_projection.png)
![RQ1 SHAP attribution](../figures/rq1_shap_bar.png)

### 1.4 RQ2 — LSTM and iTransformer forecasting skill

**Design.** Targets are the next instance's 5-dimensional request vector. Inputs are 12-step look-back windows over the arrival-ordered stream, with the 5 MinMax-scaled request fields plus Layer 1's predicted class. Both models use RevIN (normalising inputs and reversing it on the forecast) and an L1 loss, train on the first 16,221 sequences, and early-stop on the 2,863-sequence validation tail. All errors are in original units on the 4,775 held-out sequences. Confirmatory tests use the primary seed (42); five seeds (42–46) assess reproducibility. The block-length rule gave a truncation lag of 2, so **L = 13** (the floor).

**WAPE (%) by dimension, primary seed**

| Model | CPU | GPU | RDMA | Memory | Disk |
|---|---|---|---|---|---|
| Persistence (reference) | 40.03 | 56.18 | 67.52 | 41.74 | 37.49 |
| LSTM | **35.99** | 58.19 | **62.99** | **37.19** | **32.61** |
| iTransformer | 36.75 | 59.64 | 71.23 | 37.91 | 33.75 |

**H2a-1 (skill vs persistence, all 10 pairs must succeed).** Δ = WAPE(model) − WAPE(persistence), in percentage points, with 95% moving-block CIs:

| Pair | Δ [95% CI] (pp) | Skill (1 − WAPE ratio) | CI upper bound < 0 |
|---|---|---|---|
| LSTM / CPU | −4.03 [−5.12, −2.96] | 0.101 | yes |
| LSTM / GPU | +2.01 [+1.03, +2.90] | −0.036 | **no** |
| LSTM / RDMA | −4.54 [−6.86, −2.11] | 0.067 | yes |
| LSTM / Memory | −4.55 [−5.65, −3.46] | 0.109 | yes |
| LSTM / Disk | −4.88 [−5.99, −3.77] | 0.130 | yes |
| iTransformer / CPU | −3.27 [−4.39, −2.10] | 0.082 | yes |
| iTransformer / GPU | +3.46 [+2.55, +4.38] | −0.062 | **no** |
| iTransformer / RDMA | +3.71 [+0.77, +6.93] | −0.055 | **no** |
| iTransformer / Memory | −3.83 [−4.98, −2.63] | 0.092 | yes |
| iTransformer / Disk | −3.74 [−5.04, −2.39] | 0.100 | yes |

**Decision: H2a-1 not supported. 7 of 10 pairs succeed, and the intersection-union rule allows no partial success.** The result is robust: 7/10 at every block length (13, 26, 52, 104). Both models beat persistence on CPU, memory, and disk by 8–13% in relative terms. Both are significantly *worse* than persistence on GPU. iTransformer is also significantly worse on RDMA.

**H2a-2 (RDMA: LSTM vs iTransformer).** Δ_RDMA = WAPE(LSTM) − WAPE(iTransformer) = **−8.24 pp [−9.77, −6.88]**, with effect size 1 − WAPE_iT / WAPE_LSTM = −0.131.

**Decision: H2a-2(0) rejected, but the CI lies entirely below zero, which contradicts the anticipated direction.** iTransformer's RDMA error is about 13% *higher* than LSTM's. The result is robust at L = 13–104 (upper bound never above −6.65). The pre-specified Wilcoxon sensitivity analyses agree. At strides 13, 26, and 52 (N ≈ 368, 184, 92 per offset), the median two-tailed p-values are 5.0 × 10⁻⁹, 1.5 × 10⁻⁵, and 0.003. The share of offsets with p < .05 is 100%, 100%, and 85%, all favouring LSTM. The paired differences are right-skewed (median skewness 1.7–2.5), so these Wilcoxon results indicate a consistent direction rather than a clean location shift. Ljung–Box shows no residual autocorrelation (median p 0.57–0.65), which suggests the non-overlapping windows are adequately spaced.

**Why GPU fails.** `gpu_request` is binary in this trace (0 for CN, 1 for HN), and roles arrive in long runs. When the role switches, persistence is either exactly right or off by 1. The neural models output continuous values that hedge between 0 and 1. That spreads small errors across many instances, which costs more total absolute error than persistence's occasional full misses. This is a property of forecasting a binary series with a continuous L1 regressor, not a training failure.

**Reproducibility (5 seeds).** WAPE CVs are all far below the 10% criterion: LSTM 0.27–0.54%, iTransformer 0.21–2.21% (largest on RDMA, 71.44 ± 1.58). The persistence comparison and the LSTM > iTransformer ordering hold for every seed.

**Descriptive benchmarks.** MAPE is far above the 5% benchmark of Rasheed et al. (2020) on every defined dimension: LSTM CPU 82.6%, RDMA 303.5%, memory 92.8%, disk 37.7%. Persistence has 95.2%, 424.2%, 109.5%, and 45.5%. As Chapter 3 notes, the benchmark assumes knowledge of the next instance's application, which this task does not have. RDMA's modal value is 1, so small absolute errors produce very large percentage errors. MAPE is undefined for GPU.

**Layer 3 forecaster.** Selected by dimension-averaged validation-tail WAPE on the primary seed: LSTM 47.46% vs iTransformer 50.23%, so **LSTM** was chosen and frozen. The held-out results played no part in the choice.

**Sensitivity: without the 7,280 time-zero-imputed records** (Layer 2 retrained, primary seed). LSTM WAPE is 36.05 / 58.16 / 64.54 / 37.13 / 32.90 and iTransformer 36.99 / 60.90 / 73.30 / 37.97 / 34.06. H2a-1 is still not supported, and Δ_RDMA = −8.76 [−10.51, −7.24], so both conclusions are unchanged.

![RQ2 WAPE vs persistence](../figures/rq2_wape_comparison.png)
![RQ2 RDMA forecast trace](../figures/rq2_rdma_trace.png)
![RQ2 training curves (L1 loss, validation tail)](../figures/rq2_training_curves.png)

### 1.5 Freezing and the FGD pilot (Appendix A.3)

Layer 1 predictions and the LSTM forecast for all 4,775 held-out instances were saved to `results/frozen_layer12.npz` (SHA-256 recorded in `summary.json`) before the first pilot run. The pilot compared forecast-driven FGD (candidate) with reactive FGD (reference) on pilot-block segment 1 (positions 1–400, day 23.0). The replay started from the true cluster state (8,255 running instances), on pools sized on the pilot block (460 HN nodes, 557 CN nodes).

| Criterion | Result | Pass |
|---|---|---|
| F1: over-allocations (candidate) | 0 | yes |
| F2: segment arrivals never started | 0 | yes |
| T1: mean stranded-capacity share, candidate ÷ reference (+0.01) | 0.0604 vs 0.0598 → ratio 1.008 (≤ 1.05) | yes |
| T2: P95 stranded share ratio (+0.01) | 0.0905 vs 0.0902 → ratio 1.003 (≤ 1.10) | yes |
| Post-transient placements | 77 each (≥ 20) | defined |

**Outcome: validated on the first cycle.** No retest or interface revision was needed. The oracle-forecast diagnostic (mean share 0.0597) shows that even a perfect forecast barely changes fragmentation here, which explains why the candidate and reference are so close. RQ3 therefore reports the framework as *validated*.

### 1.6 RQ3 — Operational efficiency

**Design.** Ten matched runs (seeds 42–51). Each replays a random four-day window starting in days 25–27 (all windows lie in the evaluation block). About 8,700–8,900 already-running instances form the initial state, and 1,650–2,260 arrivals are evaluated per window. Each run uses homogeneous HN and CN pools (8 GPUs per HN node; 8× the P95 training request on other dimensions). Pools are sized so that P95 concurrent demand sits at 90% of capacity, which gives 462–464 HN and 570–575 CN nodes. Measurement begins after a half-day transient. All schedulers share each run's window, pools, and forecast set.

**Scheduler means over 10 runs**

| Scheduler | GPU utilization (%) | Mean queueing delay (s) | Energy proxy (HN node-h / 1,000 HN arrivals) |
|---|---|---|---|
| Round-Robin | 89.38 | 0.00 | 93,075 |
| First-Fit-Decreasing | 89.38 | 0.00 | **84,555** |
| Utilization-Threshold | 89.38 | 2.78 | 93,075 |
| Reactive FGD (ablation) | 89.38 | 21.52 | 93,071 |
| **Forecast FGD (framework)** | 89.38 | 17.96 | 93,070 |

**Paired differences, framework vs each baseline (10 runs)**

| Baseline | D_U (pp): runs framework / baseline / tie | D_L = L_b − L_fw (s): mean [bootstrap CI]; runs framework / baseline / tie |
|---|---|---|
| Round-Robin | 0.00: 0 / 0 / 10 | −17.96 [−24.8, −12.4]; 0 / 10 / 0 |
| First-Fit-Decreasing | 0.00: 0 / 0 / 10 | −17.96 [−24.7, −12.3]; 0 / 10 / 0 |
| Utilization-Threshold | 0.00: 0 / 0 / 10 | −15.18 [−21.4, −10.2]; 0 / 10 / 0 |

The bootstrap intervals treat the runs as exchangeable and are conditional on the fixed trace and simulator. They are descriptive, not significance tests.

**Decisions.**
- **C3-U not met.** Utilization is identical for every scheduler in every run (all 30 baseline–run pairs tie). No baseline outperforms the framework, so the anticipated direction is not contradicted either.
- **C3-L not met, and contradicted.** Every baseline has lower queueing delay than the framework in every run (30 of 30 pairs favour the baseline).

**Descriptive reference points vs Round-Robin** (not decision criteria): utilization improvement 0.0% (reference ≥ 18%); latency reduction undefined in all 10 runs, because Round-Robin's mean delay is below 1 s (reference ≥ 42%); energy-proxy reduction 0.01% (reference ~12%).

**Interpretation.**

1. **The utilization measure cannot separate schedulers in this design.** Chapter 3 defines utilization as time-weighted allocated GPUs over total HN GPU capacity. Every instance eventually runs, and every HN instance requests exactly one GPU. So allocated GPUs differ between schedulers only through queueing delay, and a scheduler that delays more jobs *lowers* its own utilization. With little queueing, utilization ties exactly. With more queueing, the scheduler that queues *less* has higher utilization. C3-U therefore tests "queues less than every baseline", not "packs better". This is a property of the operational definition, and it is the main methodological finding of RQ3.
2. **FGD trades latency for packing.** By design, FGD avoids placements that strand capacity, so it sometimes declines an available node and the job waits. Round-Robin and First-Fit-Decreasing place on any feasible node and almost never queue at 90% sizing. The forecast lookahead reduces FGD's delay relative to reactive FGD in 6 of 10 runs (mean 17.96 s vs 21.52 s, mostly through one run where reactive FGD reached 81.6 s), which is consistent with Chapter 3's rationale for the extension. But it does not close the gap to the static baselines.
3. **The energy proxy favours First-Fit-Decreasing**, which concentrates load onto fewer active nodes: 9.2% fewer active HN node-hours than Round-Robin. FGD's proxy is essentially Round-Robin's.

**Sensitivity analyses**

| Variant | Utilization (all schedulers) | Mean delay: RR / FFD / UT / Reactive FGD / Forecast FGD (s) | C3-U | C3-L |
|---|---|---|---|---|
| Primary: 90% sizing | 89.38% | 0.0 / 0.0 / 2.8 / 21.5 / 18.0 | not met | not met (contradicted) |
| 80% sizing | 79.44% | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | not met (all ties) | not met (all ties) |
| 95% sizing | 94.32% | 57 / 43,886 / 1,161 / 649 / 617 | not met | not met (contradicted) |
| Excluding time-zero-imputed records from the initial state | 87.99% | 0.0 / 0.0 / 15.3 / 30.6 / 27.3 | not met | not met (contradicted) |

At 80% sizing nothing queues, so every comparison ties. At 95% sizing queueing becomes substantial. On average the framework then has lower delay than First-Fit-Decreasing (whose large-first queue order starves small jobs) and Utilization-Threshold, but not Round-Robin (57 s), so C3-L still fails. Utilization still ties across all schedulers in every variant, which confirms point 1. These sensitivity results do not change any decision.

![RQ3 utilization and delay by scheduler](../figures/rq3_scheduling_comparison.png)
![RQ3 paired differences by run](../figures/rq3_paired_differences.png)

### 1.7 Sample-size adequacy re-check (Appendix A.1–A.2)

The design simulations were re-run from the archived scripts on the real held-out series. They reproduce the figures in Chapter 3 to within simulation error:

| Quantity | Chapter 3 | Re-run |
|---|---|---|
| A.1 flip rate for expected macro F1 = .90 | 0.0847 | 0.0847 |
| A.1 mean 95% CI half-width: blocks 13 / 104 / application / instance | ±.018 / ±.030 / ±.040 / ±.011 | ±.018 / ±.029 / ±.040 / ±.011 |
| A.2 H2a-1 joint power at 5% reduction (two models, range) | .76 to .99 | .84 to .99 |
| A.2 H2a-1 joint power at 10% | ≥ .90 | ≥ .96 |
| A.2 H2a-2 power at 5%: block 13 / 104 | .96 / .93 | .97 / .94 |
| A.2 H2a-2 power at 2.5%: block 13 / 104 | .88 / .85 | .88 / .87 |

So the RQ2 null results are not an artefact of low power. The design had high power for the pre-specified 5% effect, and the observed GPU and RDMA (iTransformer) effects run in the *opposite* direction, with intervals excluding zero.

### 1.8 Part 1 summary

| RQ | Hypothesis / criterion | Result |
|---|---|---|
| RQ1 | H1(a): Δ_F1 > 0 vs majority class | **Supported, robust.** Δ_F1 = 0.583 [0.566, 0.602]; macro F1 0.9997. Recoverable from a single field, and also without the GPU fields. |
| RQ2 | H2a-1: both models beat persistence on all 5 dimensions | **Not supported.** 7/10 pairs; both models fail on GPU, iTransformer also fails on RDMA. Robust. |
| RQ2 | H2a-2: iTransformer lower RDMA WAPE than LSTM | **H0 rejected in the contradicting direction.** LSTM is 8.2 pp lower [6.9, 9.8]. Robust; Wilcoxon sensitivity agrees. |
| Pilot | Forecast-FGD preserves FGD's logic (F1, F2, T1, T2) | **Validated** on the first segment (T1 1.008, T2 1.003). |
| RQ3 | C3-U: framework utilization > all baselines in all runs | **Not met.** All 30 comparisons tie; the metric is scheduler-invariant here. |
| RQ3 | C3-L: framework latency < all baselines in all runs | **Not met, contradicted.** Baselines are faster in all 30 comparisons. |

---

## Part 2 — Three-Tier Classification Framework

### Methodology and corrections to the original notebook

The original capstone notebook (`project_final.ipynb`) describes a "three-tier architecture", but its code ran the Tier 2 and Tier 3 K-Means clustering on the **full population**, independently of Tier 1's output. Lifecycle phases and AI-paradigm categories were clustered with batch/online jobs mixed in, even though those concepts apply only to AI workloads. Three corrections were made:

1. **Made genuinely hierarchical.** Tier 2 and Tier 3 now branch directly off Tier 1's `ai`/`ai-long` subset as **parallel siblings** (Tier 1 → Tier 2 and Tier 1 → Tier 3, not a chain). Tier 3 never reads Tier 2's label.
2. **Class-imbalance weighting** for Tier 1 (Random Forest `class_weight="balanced"`, XGBoost `sample_weight`) instead of unweighted training against the 71%-majority `batch` class.
3. **Fixed a scaling bug in Tier 3.** The original computes a `StandardScaler` but runs K-Means and its silhouette curve on the *unscaled* features. That inflates separation because `memory_request`/`disk_request` dominate by raw magnitude. Scaled and unscaled silhouettes are both reported below.

Tier 2 and Tier 3 also replace the original's hand-written cluster-to-label dictionaries with a **reproducible nearest-archetype assignment**. Archetypes are built from data-driven percentile anchors, each centroid is assigned to the nearest archetype in standardised space, and the distance margin is reported so ambiguous assignments are visible.

This framework keeps its original `scheduled_time` ordering for the 80/20 split. It was re-run under the Chapter 3 pinned package versions, which changed the Tier 1 numbers (below). Tiers 2 and 3 are unchanged.

### Tier 1 — Rule-based job type (batch / ai / ai-long / online)

| Model | Macro F1 |
|---|---|
| Majority-class baseline (accuracy) | 0.7133 |
| Random Forest (weighted) | 0.6578 |
| **XGBoost (weighted, best)** | **0.6621** |

Per-class F1 (XGBoost): `batch` 1.000, `ai` 0.601, `ai-long` 0.381, `online` 0.667\*.

\* `online` has only 18 instances in total and 1 in the held-out partition, so its F1 is not statistically meaningful. That single instance accounts for most of the change from the earlier run (Random Forest 0.741), where it happened to be classified correctly. Under the pinned scikit-learn 1.5.1 it is not.

![Tier 1 confusion matrix](../figures/tier1_confusion_matrix.png)
![Tier 1 feature importance](../figures/tier1_feature_importance.png)

**On `ai-long` (F1 0.38; 4,647 instances, so not a rarity issue):** the label is defined by `run_time_hours > 24`, which is known only *after* a job finishes. The classifier sees only request-time features, so it cannot fully separate `ai` from `ai-long` without information from the future. This is a property of the label definition, not a fixable model weakness.

### Tier 2 — Lifecycle phase (K-Means, ai/ai-long subset only)

| | Value |
|---|---|
| Rows clustered | 7,386 (ai/ai-long subset only) |
| Silhouette at k = 2, subset vs full population | 0.579 vs 0.462 |
| Best k by silhouette / k used | 14 / 14 (silhouette 0.683) |
| Class distribution | Tuning 2,451, Training 2,212, Inference 1,824, Preprocessing 899, **Deployment 0** |

![Tier 2 silhouette curve](../figures/tier2_silhouette_curve.png)
![Tier 2 lifecycle distribution](../figures/tier2_lifecycle_distribution.png)

The silhouette curve rises with k (0.58 at k = 2 to 0.68 at k = 14) with no clear elbow, so there is no natural "5 lifecycle phases" structure. **8 of 14 clusters are ambiguous** (within 10% of their second-nearest archetype), and **no cluster maps to "Deployment"**.

### Tier 3 — Workload category (Non AI deterministic, K-Means on the ai/ai-long subset)

`Non AI` is assigned deterministically from Tier 1. Only the ai/ai-long subset is clustered.

| | Value |
|---|---|
| AI subset rows / Non-AI rows | 7,386 / 16,485 |
| k used | 4 |
| **Silhouette, scaled (correct)** | **0.744** |
| Silhouette, unscaled, original features (replicates the bug) | 0.867 |
| Class distribution | Deep Learning 5,886, Traditional ML 912, Agentic 588, **Generative 0**, Non AI 16,485 |

![Tier 3 silhouette curve (scaled vs unscaled)](../figures/tier3_silhouette_curve.png)
![Tier 3 cluster scatter](../figures/tier3_cluster_scatter.png)

The unscaled silhouette (0.867, up to 0.89 at other k) is close to the original notebook's ~0.9999. Most of that apparent separation is therefore a magnitude artefact. The properly scaled 0.744 is the honest figure.

**Label validity warning (returned by the code):** apart from `Non AI`, the AI-paradigm labels (Generative / Agentic / Deep Learning / Traditional ML) are speculative. The trace has no field that distinguishes these paradigms (no token counts, tool-call telemetry, or model-architecture signal). The clusters differ only in communication pattern and disk footprint. Present the clusters and their centroid profiles as the finding, and the paradigm names as an interpretive layer only.

### Joint coverage

All 7,386 ai/ai-long instances receive both a Tier 2 and a Tier 3 label (100% coverage, asserted row by row). `batch`/`online` rows never receive a Tier 2 label and always resolve to `Non AI` in Tier 3. The per-instance table is in `results/tier_joint_classification.csv`.

### Part 2 summary

| Tier | Method | Key metric | Result |
|---|---|---|---|
| 1 | XGBoost, class-weighted | Macro F1 | 0.662 (baseline accuracy 0.713); `ai` 0.60, `ai-long` 0.38 (structurally capped) |
| 2 | K-Means on ai subset, nearest-archetype | Silhouette | 0.683 at k = 14; no elbow; "Deployment" never matched |
| 3 | Non AI deterministic + K-Means on ai subset | Silhouette (scaled) | 0.744 (unscaled 0.867 shows the original ~0.9999 was a scaling artefact); "Generative" never matched |
| Coverage | Tier 1 → {Tier 2, Tier 3} in parallel | — | 100% of 7,386 AI rows |

---

## Limitations and recommendations for the Chapter 4 / 5 write-up

1. **RQ3's utilization criterion needs rethinking or an explicit limitation.** As operationalised, time-weighted allocated GPUs over total capacity is identical across schedulers whenever every job eventually runs. It can only rise for a scheduler that queues less, and every HN job here requests exactly one GPU. C3-U is therefore unattainable through better packing. Measures that capture what FGD is designed to improve would be: stranded or fragmented capacity, the number of nodes needed to serve the same load, or utilization of *active* nodes.
2. **The latency result is a genuine negative finding.** At realistic sizing, fragmentation-aware placement costs a few seconds to tens of seconds of extra queueing compared with greedy baselines. The forecast lookahead recovers part of that cost relative to reactive FGD, but not enough to beat Round-Robin. Report it as a trade-off, not a failure of implementation.
3. **Round-Robin's latency is below 1 s at 90% sizing**, so the chapter's own rule makes the 42% reduction undefined in all 10 runs. The practical reference points (18% / 42% / 12%) were derived from other environments and do not transfer to this trace and simulator.
4. **RQ2's GPU result reflects the target's binary nature.** A continuous L1 forecaster cannot beat persistence on a 0/1 series that arrives in long runs. Treating the GPU dimension as a classification target, or reusing Layer 1's class, would be the natural extension.
5. **Cross-variate attention did not help.** iTransformer is worse than LSTM on every dimension and significantly worse on RDMA, with high design power. The chapter's motivating claim (GPU–RDMA co-movement captured by cross-variate attention) is not supported on next-instance forecasting in this trace.
6. **RQ1 confirms recoverability, not understanding.** The role is recoverable from `gpu_request` alone and also from `cpu_request` alone. The chapter's framing ("structural recoverability of a scheduler convention") is the right one, and the redundancy of the `cpu_request` signal is worth adding to it.
7. **Single trace, simulated scheduling.** All results are conditional on the Alibaba trace and the Appendix A.4 simulator. RQ3's ten runs are overlapping replicates, not independent samples. Cross-provider validation and a staged live pilot remain necessary before generalising.
8. **Tier 3 paradigm labels lack construct validity**, and **`ai-long` is structurally capped** by a label defined on post-outcome information.

## Reproducibility

```bash
cd digital_twin
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt                 # Chapter 3 pinned versions
python scripts/run_pipeline.py                  # full protocol (integrity -> RQ1 -> RQ2 -> freeze -> pilot -> RQ3 -> sensitivity)
python scripts/rerun_rq3.py                     # pilot + RQ3 only, from the checksum-verified frozen forecast
python scripts/ch3_rq1_precision.py             # Appendix A.1
python scripts/ch3_rq2_joint_power.py           # Appendix A.2 (H2a-1)
python scripts/rq2_power.py                     # Appendix A.2 (H2a-2)
python scripts/run_tier_classification.py       # Part 2
pytest tests/ -v
```

Every number in this report is in `results/summary.json` (protocol), `results/pilot_log.json`, `results/design_rq1_precision.json`, `results/design_rq2_joint_power.json`, `results/design_rq2_pairwise_power.json`, and `results/tier_classification_summary.json`. All figures are in `figures/`.
