from pathlib import Path

from digital_twin import rq1_classification


def test_rq1_run(synthetic_train_test, tmp_path: Path):
    train_df, test_df = synthetic_train_test
    out = rq1_classification.run(train_df, test_df, output_dir=tmp_path, seeds=[42, 43], n_boot=300)
    r = out["results"]

    for key in ["macro_f1", "majority_macro_f1", "h1", "h1_robust", "h1_sensitivity", "benchmark_090",
                "single_field_rule", "gpu_feature_ablation", "retrospective_run_time", "clustering_check",
                "top3_shap_features", "seed_reproducibility", "block_length_rule"]:
        assert key in r

    assert r["features"] == rq1_classification.RQ1_FEATURES and "run_time_minutes" not in r["features"]
    assert r["benchmark_090"]["role"] == "descriptive only"
    assert set(r["h1_sensitivity"]) >= {"block_13", "block_26", "block_52", "block_104", "application_cluster", "instance_level"}
    # gpu_request separates the synthetic roles perfectly, as in the real trace.
    assert r["single_field_rule"]["macro_f1"] == 1.0
    assert r["h1"]["ci_low"] <= r["h1"]["estimate"] <= r["h1"]["ci_high"]
    assert r["h1"]["supported"] == (r["h1"]["ci_low"] > 0)
    assert len(out["predicted_class_train"]) == len(train_df)
    assert len(out["predicted_class_test"]) == len(test_df)
    for f in ["rq1_confusion_matrix.png", "rq1_shap_bar.png", "rq1_pca_projection.png"]:
        assert (tmp_path / f).exists()
