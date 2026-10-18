from typing import Any


def build_summary(rq1: dict[str, Any], rq2: dict[str, Any], rq3: dict[str, Any]) -> str:
    r1, r2 = rq1["results"], rq2["results"]
    lstm_str = [f"{m:.2f}+/-{s:.2f}%" for m, s in zip(r2["lstm_mape_mean"], r2["lstm_mape_std"])]
    itrans_str = [f"{m:.2f}+/-{s:.2f}%" for m, s in zip(r2["itransformer_mape_mean"], r2["itransformer_mape_std"])]
    return f"""
{'=' * 65}
RESEARCH HYPOTHESES FINAL SUMMARY
{'=' * 65}

RQ1 - Workload Classification Accuracy (CN vs HN)
-----------------------------------------------------
  XGBoost Macro F1        : {r1['macro_f1']:.4f}
  Majority-class baseline : {r1['majority_baseline_accuracy']:.4f}
  H1(0) (F1<=0.50) rejected : {r1['h0_rejected']}
  H1(a) (F1>0.90) supported : {r1['h1_f1_met']}
  Top-3 SHAP features     : {r1['top3_shap_features']}
  SHAP H1 met              : {r1['h1_shap_met']}
  ROC-AUC                  : {r1['roc_auc']:.4f}
  KMeans/role silhouette   : {r1['silhouette_score']:.4f}  (cluster-role agreement {r1['cluster_role_agreement']:.4f})

RQ2 - LSTM/iTransformer Prediction Fidelity ({r2['n_seeds']}-seed mean +/- std, 5% MAPE threshold)
---------------------------------------------------------------------------------
  LSTM   MAPE : {lstm_str}
  iTrans MAPE : {itrans_str}
  LSTM all <5%   : {r2['lstm_all_under_threshold']}
  iTrans all <5% : {r2['itransformer_all_under_threshold']}
  Wilcoxon RDMA, two-tailed (p<0.05) : {r2['wilcoxon_rdma_significant']}  (p={r2['wilcoxon_rdma_p']:.4g}, favors {r2['wilcoxon_rdma_favors']})
  H2(a) RDMA sub-claim supported (significant AND favors iTransformer) : {r2['h2_rdma_supported']}

RQ3 - Operational Efficiency vs Baselines (Fragmentation Gradient Descent, {rq3['n_seeds']}-seed Wilcoxon)
-------------------------------------------------------------------------------------------
  Latency reduction vs RR : {rq3['latency_reduction_pct']:.1f}%  (target >=42%: {rq3['latency_target_met']})
  Utilization gain vs RR  : {rq3['utilization_gain_pct']:.1f}%  (target >=18%: {rq3['utilization_target_met']})
  Energy reduction proxy  : {rq3['energy_reduction_pct']:.1f}%  (target >=12%: {rq3['energy_target_met']})
  All Wilcoxon significant, two-tailed (Bonferroni): {rq3['all_wilcoxon_significant']}
  H3(a) fully met          : {rq3['h3_fully_met']}
"""
