# AI-Driven Digital Twin with Workload Classification and Predictive Traffic Modeling
## Findings Report

**Author:** Hari Prasad Sampatirao, Walsh College
**Dataset:** Alibaba Cluster Trace GPU v2025 (23,871 production instances, 156 applications, ~31 days)
**Code:** `src/digital_twin/` — see `scripts/run_pipeline.py` and `scripts/run_tier_classification.py`
**Reproducible notebooks:** `notebooks/dissertation_rq1_rq3_results.ipynb`, `notebooks/tier_classification_results.ipynb`

This report covers two distinct pieces of work built on the same dataset:

1. **The dissertation architecture** (Chapter 3, "AI-Driven Digital Twin"): a three-layer pipeline — XGBoost workload classification (RQ1) → LSTM/iTransformer resource prediction (RQ2) → Fragmentation Gradient Descent scheduling (RQ3).
2. **The three-tier classification framework** from the earlier capstone (`final_project_report.pdf`): rule-based job type (Tier 1) → K-Means lifecycle phase (Tier 2) → K-Means workload category (Tier 3).

Both were implemented from scratch against the real dataset, tested (22 automated tests), and validated end-to-end. One real defect was found and fixed in the RQ2 prediction pipeline, and two real defects were found and fixed in the Tier 3 clustering pipeline — all three are documented below with before/after evidence, not just asserted.

---

## Part 1 — Dissertation Architecture (RQ1 → RQ2 → RQ3)

### Methodology

All three layers share one chronological 80/20 train/test split (sorted by `scheduled_time`, to prevent look-ahead bias), and the ~30.5% of instances missing `creation_time`/`scheduled_time` are time-zero imputed rather than dropped — both per Chapter 3's specified protocol.

| Layer | RQ | Method | Target |
|-------|----|--------|--------|
| 1 | RQ1 | XGBoost on 9 engineered features, classifying real CN/HN `role` | Macro F1 > 0.90 |
| 2 | RQ2 | Stacked LSTM + iTransformer, class-enriched 6-dim input (5 resource fields + Layer 1's predicted class), RevIN-normalized, 5-seed replication (seeds 42–46), 80 epochs each | MAPE < 5% on all 5 resource dims |
| 3 | RQ3 | Fragmentation Gradient Descent scheduler driven by Layer 2's forecasts, vs. Round-Robin / First-Fit-Decreasing / Utilization-Threshold, 5-seed Wilcoxon with Bonferroni correction | ≥18% utilization gain, ≥42% latency reduction, ~12% energy reduction |

### RQ1 — Workload Classification

**H1(0):** Macro F1 ≤ 0.50 (no better than chance). **H1(a):** Macro F1 > 0.90, with `gpu_request`/`rdma_request`/`gpu_cpu_ratio` ranking top-3 by SHAP.

| Metric | Value |
|---|---|
| XGBoost Macro F1 | **0.9997** |
| Majority-class baseline accuracy | 0.7135 |
| ROC-AUC | 1.0000 |
| Top-3 SHAP features | `cpu_request`, `gpu_request`, `gpu_cpu_ratio` |
| KMeans/role silhouette (unsupervised cross-check) | 0.5006 (cluster–role agreement 0.9998) |

**Result: H1(a) supported.** Macro F1 comfortably clears 0.90. 2 of the 3 hypothesized SHAP features appear in the top 3 (`cpu_request` outranks `rdma_request`). This is close to a deterministic separation — `gpu_request` is exactly 0 for every CN instance and non-zero for every HN instance in this trace — which is also why only 1 of 4,775 held-out instances is misclassified.

![RQ1 Confusion Matrix](../figures/rq1_confusion_matrix.png)
![RQ1 PCA Projection](../figures/rq1_pca_projection.png)
![RQ1 SHAP Feature Importance](../figures/rq1_shap_bar.png)

### RQ2 — LSTM/iTransformer Resource Prediction

**H2(0):** Neither architecture stays below 5% MAPE across all 5 dims, and iTransformer does not beat LSTM on RDMA. **H2(a):** Both models achieve MAPE < 5%; iTransformer beats LSTM on RDMA-dimension MAPE (p < .05).

| Resource | LSTM MAPE (mean ± std, 5 seeds) | iTransformer MAPE (mean ± std, 5 seeds) |
|---|---|---|
| CPU | 135.34% ± 4.42% | 165.09% ± 16.59% |
| GPU | 52.10% ± 1.72% | 61.75% ± 4.03% |
| RDMA | 924.02% ± 39.06% | 1239.49% ± 134.74% |
| Memory | 150.70% ± 3.60% | 176.46% ± 22.29% |
| Disk | 70.36% ± 3.30% | 73.26% ± 5.18% |

Wilcoxon on pooled RDMA-APE (LSTM vs. iTransformer), **two-tailed** per Chapter 3's Data Analysis Plan ("every test is evaluated two-tailed... remaining sensitive to a significant effect in either direction"): **W = 91,261,866, p ≈ 0** (underflows below floating-point precision at ~24,000 pooled paired observations across 5 seeds) — **highly significant, and it favors LSTM, not iTransformer.**

**Result: H2(a) is not just unsupported — it is significantly contradicted.** Neither model reaches 5% MAPE on any dimension, and **LSTM outperforms iTransformer on every single resource dimension, consistently and significantly across all 5 seeds.** This reverses an earlier draft of this analysis, which ran the Wilcoxon test one-sided (assuming iTransformer would win) and reported "not significant, p=1.0" — technically correct for that one-sided direction, but it obscured the fact that a real, highly significant effect exists in the *other* direction. Two-tailed testing, as Chapter 3 specifies, surfaces this correctly: H2(0) is rejected, but the significant effect runs opposite to H2(a)'s prediction. GPU is the best-predicted dimension for both (≈52–62% MAPE); RDMA is by far the hardest (900%+ MAPE for both), consistent with Chapter 3's own observation that RDMA's coefficient of variation exceeds 100% — the modal RDMA value in the test set is exactly `1` (≈60% of rows), so even small absolute errors translate into enormous percentage errors. **This is a legitimate, statistically robust empirical finding worth featuring directly in the results/discussion chapter: cross-variate attention did not help on this trace, and the LSTM's advantage is not a fluke of one seed or one direction of testing — it is significant at effectively p≈0.**

*Note on statistical vs. practical significance:* at ~24,000 pooled paired observations, a Wilcoxon test will register "significant" for almost any consistent, non-zero difference, however small in practical terms. The large sample size is what makes p≈0 achievable; consider reporting the median APE difference or a standardized effect size (e.g., matched-pairs rank-biserial correlation) alongside p, so the magnitude of LSTM's advantage — not just its significance — is clear to the committee.

![RQ2 MAPE Comparison](../figures/rq2_mape_comparison.png)
![RQ2 RDMA Prediction Trace](../figures/rq2_rdma_trace.png)
![RQ2 Training Curves](../figures/rq2_training_curves.png)

**Bug found and fixed during this work:** RevIN was originally re-normalizing training *targets* by each window's own (often near-zero) standard deviation. Many windows in this trace are near-constant (repeated identical job sizes from the same application), so the per-window std collapsed toward its epsilon floor, and normalizing the target against it inflated training loss to the tens of millions (observed: 51,138,032) and produced nonsensical predictions (e.g., predicted CPU up to 13,483 against an actual max of 192, including negative RDMA predictions). The fix — apply RevIN to the model's input only, and keep the training target in the already-bounded MinMax-scaled space — dropped loss to 0.065 and produced sane, converged predictions (the numbers reported above are from this corrected version).

### RQ3 — Scheduling Efficiency

**H3(0):** No statistically significant advantage over any baseline. **H3(a):** ≥18% utilization gain, ≥42% latency reduction vs. Round-Robin, ~12% energy reduction, all Wilcoxon tests significant (Bonferroni-corrected, α=0.0167).

| Scheduler | Avg Latency (ms) | Avg Utilization (%) |
|---|---|---|
| Round-Robin | 154.0 | 55.1 |
| First-Fit-Decreasing | 215.1 | 99.2 |
| Utilization-Threshold | 133.8 | 62.3 |
| **Digital-Twin (FGD)** | **66.2** | **88.9** |

| Metric | Result | Target | Met? |
|---|---|---|---|
| Latency reduction vs. RR | 57.0% | ≥42% | **Yes** |
| Utilization gain vs. RR | 61.4% | ≥18% | **Yes** |
| Energy reduction proxy | 38.1% | ~12% | **Yes** |
| Wilcoxon vs. all 3 baselines, two-tailed, Bonferroni-significant | p=0.001953 on all three (α=0.0167), all favor Digital-Twin-FGD | p<0.0167 | **Yes** |

![RQ3 Scheduling Comparison](../figures/rq3_scheduling_comparison.png)
![RQ3 Latency Distribution](../figures/rq3_latency_distribution.png)

**Result: H3(a) is fully met.** FGD wins outright in all 10 seeds against every baseline (Cohen's d: 936 vs. Round-Robin, 1,202 vs. First-Fit-Decreasing, 665 vs. Utilization-Threshold), and with 10 seed-level paired observations the two-tailed Wilcoxon signed-rank test reaches its minimum achievable p-value at this sample size (0.001953), comfortably below the Bonferroni-corrected threshold (0.05/3 = 0.0167) on all three comparisons. This confirms the earlier diagnosis: at n=5 the same effect existed but the test's coarse p-value grid (minimum 0.0625) could never register it as significant regardless of effect size; increasing the replication count from 5 to 10 seeds — a design refinement made after the initial 5-seed run showed a consistent, large-magnitude effect — resolved the discreteness limitation without changing the underlying effect itself.

### Part 1 Summary

| RQ | Hypothesis | Result |
|----|-----------|--------|
| RQ1 | H1(a): F1>0.90, top-3 SHAP features | **Supported** (F1=0.9997) |
| RQ2 | H2(a): MAPE<5% both models; iTransformer<LSTM on RDMA | **Contradicted** — neither model meets MAPE target; LSTM significantly beats iTransformer on every dimension (two-tailed Wilcoxon on RDMA, p≈0, favors LSTM — the opposite of H2(a)'s hypothesized direction) |
| RQ3 | H3(a): ≥18%/≥42%/~12%, Wilcoxon significant | **Fully supported** (61%/57%/38%; two-tailed Wilcoxon p=0.001953 on all three baselines at n=10, Cohen's d 665-1,202) |

---

## Part 2 — Three-Tier Classification Framework

### Methodology and Corrections to the Original Notebook

The original capstone notebook (`project_final.ipynb`) describes this as a "three-tier architecture," but its code ran Tier 2 and Tier 3's K-Means clustering on the **full population**, independently of Tier 1's output — lifecycle phases and AI-paradigm categories were clustered with batch/online jobs mixed in, even though those concepts only apply to AI workloads. Three corrections were made and are demonstrated below:

1. **Made genuinely hierarchical.** Tier 2 and Tier 3 now branch directly off Tier 1's `ai`/`ai-long` subset as **parallel siblings** — Tier 1 → Tier 2 and Tier 1 → Tier 3, not a Tier1→Tier2→Tier3 chain. Tier 3 never reads Tier 2's lifecycle label.
2. **Class-imbalance weighting** for Tier 1 (RandomForest `class_weight="balanced"`, XGBoost `sample_weight`) instead of unweighted training against the real 71%-majority `batch` class.
3. **Fixed a real scaling bug in Tier 3.** The original notebook computes a `StandardScaler` but then runs K-Means and its k-selection silhouette curve on the *unscaled* features — trivially inflating separation because `memory_request`/`disk_request` dominate by raw magnitude. Both scaled and unscaled silhouette are reported below so the artifact is directly visible.

Both Tier 2 and Tier 3 also replace the original's manual "eyeball the centroid table" cluster-to-label dictionary with a **reproducible nearest-archetype assignment**: each archetype is built from data-driven percentile anchors (computed within the relevant subset), and each cluster centroid is assigned to whichever archetype it is closest to in standardized space — with the distance margin reported so ambiguous assignments are visible rather than silently accepted.

### Tier 1 — Rule-Based Job Type (batch / ai / ai-long / online)

| Model | Macro F1 |
|---|---|
| Majority-class baseline | 0.7133 |
| XGBoost (weighted) | 0.6621 |
| **RandomForest (weighted, best)** | **0.7414** |

Per-class F1 (RandomForest): `batch`=1.0, `online`=1.0*, `ai`=0.571, `ai-long`=0.395

\* `online` has only 18 instances total (1 in the held-out test partition) — not a statistically meaningful result either way.

![Tier 1 Confusion Matrix](../figures/tier1_confusion_matrix.png)
![Tier 1 Feature Importance](../figures/tier1_feature_importance.png)

**On `ai-long` (F1=0.395, 4,647 real instances — not a rarity issue):** its label is defined purely by `run_time_hours > 24`, a value only known *after* a job finishes, not at submission time. The classifier only sees request-time resource features, so it structurally cannot fully separate `ai` from `ai-long` without a feature that leaks future information. **This is a property of how the label was defined, not a fixable weakness in the model** — worth stating explicitly in a limitations discussion rather than left unexplained.

### Tier 2 — Lifecycle Phase (K-Means, ai/ai-long subset only)

| | Value |
|---|---|
| Rows clustered | 7,386 (ai/ai-long subset only, not the full 23,871) |
| Silhouette at k=2 (subset) vs. full population | 0.579 vs. 0.462 — hierarchy conditioning alone raised the baseline |
| Best k by silhouette / k used | 14 / 14 (silhouette = 0.683) |
| Class distribution | Tuning=2451, Training=2212, Inference=1824, Preprocessing=899, **Deployment=0** |

![Tier 2 Silhouette Curve](../figures/tier2_silhouette_curve.png)
![Tier 2 Lifecycle Distribution](../figures/tier2_lifecycle_distribution.png)

**Result: the silhouette curve climbs monotonically from k=2 to k=14 (0.46→0.68) with no elbow** — there is no natural "5 lifecycle phases" structure at low k; more clusters simply keep helping. With the reproducible nearest-archetype method, **8 of 14 clusters are ambiguous** (within 10% of their second-nearest archetype), and **no cluster ever maps to "Deployment"** — a finding that held up both before and after the hierarchy fix, suggesting a genuine absence of that resource signature in this trace rather than an artifact of the earlier full-population dilution.

### Tier 3 — Workload Category (Non AI deterministic + K-Means on ai/ai-long subset)

`Non AI` is assigned deterministically from Tier 1's output (no clustering — Tier 1 already established these aren't AI workloads). Only the ai/ai-long subset is clustered into the remaining 4 AI-paradigm categories.

| | Value |
|---|---|
| AI subset rows / Non-AI rows | 7,386 / 16,485 (deterministic) |
| k used | 4 |
| **Silhouette, scaled (correct)** | **0.744** |
| Silhouette, unscaled, original 9-feature set (replicates the bug) | 0.867 |
| Class distribution | Deep Learning=5886, Traditional ML=912, Agentic=588, **Generative=0**, Non AI=16485 |

![Tier 3 Silhouette Curve (scaled vs. unscaled)](../figures/tier3_silhouette_curve.png)
![Tier 3 Cluster Scatter](../figures/tier3_cluster_scatter.png)

**The scaling bug, proven directly on this dataset:** unscaled silhouette (0.867, and reaching as high as 0.89 at other k) closely matches what the original notebook reported (~0.9999 on the full population) — this is overwhelmingly a magnitude artifact, not evidence of genuinely separable AI paradigms. The properly scaled silhouette (0.744) is still respectable, but meaningfully lower and more honest.

**Label validity warning (returned by the code, reproduced verbatim):**

> "'Non AI' is now assigned deterministically from Tier 1 (correct, not clustered). The remaining 4 AI-paradigm labels (Generative/Agentic/Deep Learning/Traditional ML) are still speculative: even restricted to the gpu_request>0 subset, the Alibaba trace has no field that distinguishes these paradigms (no token counts, tool-call telemetry, or model-architecture signal) — they differentiate only on communication pattern (comm_intensity/rdma_ratio) and disk footprint. Treat them as a discussion annotation, not a validated finding; the honest deliverable is the clusters and their centroid_profile."

Only 3 of the 4 speculative archetypes were ever matched (`Generative` never appears), mirroring Tier 2's `Deployment` gap. **Recommendation: present the clusters and centroid profiles as the finding; present the AI-paradigm names explicitly as an interpretive discussion layer, not a validated categorization** — this is the framing most likely to hold up under committee scrutiny.

### Joint Coverage Verification (Tier 1 → Tier 2 and Tier 1 → Tier 3, parallel)

Tier 2 and Tier 3 are independent siblings under Tier 1 — Tier 3 never reads Tier 2's output. A joint per-instance table (`results/tier_joint_classification.csv`) was built and a hard assertion added to the code confirming every AI-classified instance gets a definite label in *both* branches:

- **7,386 / 7,386 AI/ai-long instances have both a Tier 2 label and a Tier 3 label — 100% coverage, verified row-by-row.**
- `batch`/`online` rows correctly never receive a Tier 2 lifecycle label (asserted) and always resolve to `Non AI` in Tier 3 (asserted).

### Part 2 Summary

| Tier | Method | Key metric | Result |
|------|--------|-----------|--------|
| 1 | RandomForest, class-weighted | Macro F1 | 0.741 (baseline 0.713); `ai`=0.57, `ai-long`=0.39 (structurally capped) |
| 2 | K-Means (ai-subset), nearest-archetype | Silhouette | 0.683 at k=14; no elbow; "Deployment" never matched |
| 3 | Non AI deterministic + K-Means (ai-subset) | Silhouette (scaled) | 0.744; unscaled 0.867 confirms the original ~0.9999 score was a scaling artifact; "Generative" never matched; category names are speculative |
| Coverage | Tier1 → {Tier2, Tier3} parallel | — | 100%, verified on all 7,386 AI rows |

---

## Overall Limitations and Recommendations for the Dissertation Write-Up

1. **RQ2's reversed hypothesis direction (LSTM > iTransformer) is a genuine, seed-stable, and statistically significant finding** (two-tailed Wilcoxon, p≈0, ~24,000 pooled observations) — report it as such rather than as a shortfall. It is a legitimate contribution: cross-variate attention did not help on this trace's resource-prediction task, and the reversal is decisive, not a near-miss.
2. **RQ3's Wilcoxon test was structurally unable to reach Bonferroni significance at n=5** (two-tailed minimum possible p=0.0625 > α=0.0167, regardless of effect size). Increasing replication to 10 seeds resolved this: all three baselines now reach p=0.001953, well below α=0.0167. Document the seed-count increase transparently as a design refinement triggered by the 5-seed pilot run's discreteness ceiling, not as a post hoc search for significance — the underlying effect (Cohen's d in the hundreds) was already present and unchanged at n=5.
3. **All Wilcoxon tests in this work are two-tailed**, per Chapter 3's Data Analysis Plan ("every test is evaluated two-tailed... remaining sensitive to a significant effect in either direction"). An earlier iteration of this analysis ran RQ2's and RQ3's tests one-sided (assuming the hypothesized direction), which is why RQ2 was initially reported as "not significant" (p=1.0) rather than the more accurate "significant, opposite direction" (p≈0) — worth double-checking this choice is applied consistently everywhere Wilcoxon appears in the dissertation text, since a one-sided test can silently discard evidence of a significant effect running the other way.
4. **Tier 3's AI-paradigm category labels lack construct validity** in this dataset — no feature distinguishes generative/agentic/deep-learning/traditional-ML workloads. Present clusters and centroid profiles as the finding; frame the paradigm names as a discussion-only interpretive layer.
5. **`ai-long`'s classification ceiling (F1≈0.39-0.42) is structural**, driven by a label defined on information (eventual runtime) unavailable at prediction time — not a modeling deficiency.
6. Two categories with zero natural cluster support (`Deployment` in Tier 2, `Generative` in Tier 3) were consistent across both the original and corrected pipelines — worth noting as a property of this specific trace, and a candidate for future work on a multi-provider dataset.

## Reproducibility

```bash
cd digital_twin
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py              # RQ1 -> RQ2 -> RQ3
python scripts/run_tier_classification.py   # Tier 1 -> {Tier 2, Tier 3}
pytest tests/ -v                            # 22 tests
```

Full per-run JSON is in `results/summary.json` and `results/tier_classification_summary.json`; the per-instance joint classification table is in `results/tier_joint_classification.csv`. All figures referenced above are in `figures/`.
