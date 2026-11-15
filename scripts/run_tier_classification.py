#!/usr/bin/env python3
"""Runs the 3-tier classification framework (project_final.ipynb / final_project_report.pdf)
re-implemented in src/digital_twin/tier_classification.py, with the scaling-bug fix and
reproducible archetype-based cluster labeling documented there."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digital_twin import data, tier_classification as tc
from digital_twin.config import DEFAULT_DATA_PATH, FIGURES_DIR, RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 3-tier classification framework")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--tier2-k", type=int, default=None, help="Force Tier 2 k instead of using best-by-silhouette")
    parser.add_argument("--tier3-neutral-labels", action="store_true",
                         help="Use Category_0..4 instead of speculative AI-paradigm names for Tier 3")
    args = parser.parse_args()

    print(f"Loading dataset from {args.data_path} ...")
    df = data.load_and_prepare(args.data_path)
    train_df, test_df, _ = data.chronological_split(df, sort_col="scheduled_time")
    print(f"Prepared dataset: {df.shape}  (train {len(train_df)} / test {len(test_df)})")

    print("\n--- Tier 1: rule-based job type (batch/ai/ai-long/online) + RF/XGBoost ---")
    tier1 = tc.run_tier1(train_df, test_df, args.figures_dir)
    print(f"Classes: {tier1['classes']}")
    print(f"Majority-class baseline accuracy: {tier1['majority_baseline_accuracy']:.4f}")
    print(f"RandomForest macro F1: {tier1['random_forest_macro_f1']:.4f}")
    print(f"XGBoost macro F1: {tier1['xgboost_macro_f1']:.4f}  (best model: {tier1['best_model']})")
    print(f"{tier1['best_model']} per-class F1: {tier1['best_model_per_class_f1']}")

    print("\n--- Tier 2: lifecycle phase (K-Means + nearest-archetype labeling) ---")
    tier2 = tc.run_tier2(df, args.figures_dir, optimal_k_override=args.tier2_k)
    print(f"Silhouette by k: {tier2['silhouette_by_k']}")
    print(f"Best k by silhouette: {tier2['best_k_by_silhouette']}  |  k used: {tier2['k_used']} (silhouette={tier2['silhouette_at_k_used']:.3f})")
    print(f"Cluster -> label: {tier2['cluster_to_label']}")
    print(f"Class distribution: {tier2['class_distribution']}")
    print(f"XGBoost macro F1 on pseudo-labels: {tier2['xgboost_macro_f1_on_pseudo_labels']:.4f}")
    print(f"Quality assessment: {tier2['quality_assessment']}")

    print("\n--- Tier 3: workload category (Non AI deterministic + K-Means on ai/ai-long subset) ---")
    tier3 = tc.run_tier3(df, args.figures_dir, use_speculative_labels=not args.tier3_neutral_labels)
    print(f"AI subset rows: {tier3['n_ai_subset_rows']}  |  Non-AI rows (deterministic): {tier3['n_non_ai_rows']}")
    print(f"k used: {tier3['k_used']}")
    print(f"Silhouette, SCALED, 5 differentiating features (correct):   {tier3['silhouette_at_k_used_scaled']:.4f}")
    print(f"Silhouette, UNSCALED, original 9-feature set (replicates notebook's scaling bug): {tier3['silhouette_at_k_used_unscaled_orig_features']:.4f}")
    print(f"Cluster -> label: {tier3['cluster_to_label']}")
    print(f"Class distribution: {tier3['class_distribution']}")
    print(f"\n*** {tier3['label_validity_warning']} ***")

    print("\n--- Joint table: Tier 1 -> Tier 2 and Tier 1 -> Tier 3 (parallel, not chained) ---")
    joint = tc.build_joint_table(df, tier2, tier3)
    ai_mask = joint["job_type_rule"].isin(tc.AI_JOB_TYPES)
    print(f"AI/ai-long instances: {int(ai_mask.sum())}  |  all have a Tier 2 label: "
          f"{joint.loc[ai_mask, 'life_cycle_classification'].notna().all()}  |  "
          f"all have a Tier 3 label: {joint.loc[ai_mask, 'work_load_category'].notna().all()}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    joint_path = args.results_dir / "tier_joint_classification.csv"
    joint.to_csv(joint_path, index=False)
    print(f"Joint per-instance table written to {joint_path}")

    summary = {
        "tier1": tier1,
        "tier2": {k: v for k, v in tier2.items() if k != "instance_labels"},
        "tier3": {k: v for k, v in tier3.items() if k != "instance_labels"},
    }
    out_path = args.results_dir / "tier_classification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Results written to {out_path}")
    print(f"Figures saved to {args.figures_dir}")


if __name__ == "__main__":
    main()
