#!/usr/bin/env python3
"""Run the Chapter 3 (final) protocol end to end:

  integrity checks -> screening -> Layer 1 / RQ1 -> Layer 2 / RQ2
  -> freeze Layers 1-2 (forecast saved + SHA-256) -> FGD pilot on the pilot block (logged)
  -> RQ3 on the evaluation block -> sensitivity analyses -> summary
"""
import argparse
import platform
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from digital_twin import data, eda, pilot_fgd, report, rq1_classification, rq2_prediction, rq3_scheduling, screening
from digital_twin.config import (
    DEFAULT_DATA_PATH, FIGURES_DIR, N_BOOTSTRAP, RANDOM_SEED, RESOURCE_COLS, RESOURCE_NAMES, RESULTS_DIR,
    RQ3_SEEDS, SEEDS, SIZING_SENSITIVITY,
)
from digital_twin.stats_utils import dump_json, sha256_file


def versions() -> dict:
    pkgs = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib", "seaborn",
            "xgboost", "tensorflow", "keras", "shap"]
    out = {"python": platform.python_version()}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def freeze_layers(results_dir: Path, parts, rq1_out, rq2_out) -> dict:
    """Save Layer 1 predictions and the Layer 2 forecast with checksums before the pilot."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "frozen_layer12.npz"
    np.savez(
        path,
        heldout_instance_sn=parts.heldout["instance_sn"].to_numpy().astype(str),
        layer1_predicted_class=np.asarray(rq1_out["predicted_class_test"]),
        layer2_forecast=np.asarray(rq2_out["forecast_test"]),
    )
    return {"file": str(path.name), "sha256": sha256_file(path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    ap.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--epochs", type=int, default=80, help="Max epochs per seed (early stopping on the validation tail)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="Layer 1-2 replication seeds (default 42-46)")
    ap.add_argument("--rq3-seeds", type=int, nargs="+", default=RQ3_SEEDS, help="RQ3 run seeds (default 42-51)")
    ap.add_argument("--n-boot", type=int, default=N_BOOTSTRAP, help="Bootstrap resamples (default 10,000)")
    ap.add_argument("--skip-rq2", action="store_true", help="Skip Layer 2 training; RQ3 then uses persistence as a stand-in")
    ap.add_argument("--skip-sensitivity", action="store_true",
                    help="Skip the 80%%/95%% sizing and time-zero-exclusion sensitivity analyses")
    args = ap.parse_args()
    np.random.seed(RANDOM_SEED)

    summary: dict = {"environment": versions()}

    print(f"Loading {args.data_path} and running Appendix A.5 integrity checks ...")
    df = data.load_and_prepare(args.data_path)
    parts = data.make_partitions(df)
    summary["integrity"] = data.verify_partitions(parts)
    print(f"  passed: {summary['integrity']}")

    summary["screening"] = screening.run(parts.train, args.figures_dir)
    eda.plot_resource_distributions(parts.train, args.figures_dir)

    print("\nLayer 1 / RQ1: XGBoost CN/HN recoverability ...")
    rq1_out = rq1_classification.run(parts.train, parts.heldout, args.figures_dir, seeds=args.seeds, n_boot=args.n_boot)
    summary["rq1"] = rq1_out["results"]

    if args.skip_rq2:
        raw = parts.stream[RESOURCE_COLS].to_numpy(dtype=float)
        rq2_out = {"results": None, "forecast_test": raw[len(parts.train) - 1:-1]}
    else:
        print("\nLayer 2 / RQ2: LSTM + iTransformer forecasting skill ...")
        rq2_out = rq2_prediction.run(parts.train, parts.heldout, rq1_out["predicted_class_train"],
                                     rq1_out["predicted_class_test"], args.figures_dir,
                                     seeds=args.seeds, epochs=args.epochs, n_boot=args.n_boot)
        y, p = rq2_out["actual_test"], rq2_out["persistence_test"]
        screening.plot_loss_difference_acf(
            {f"{m}/{RESOURCE_NAMES[d]}": np.abs(y[:, d] - rq2_out["forecasts_by_model"][m][:, d]) - np.abs(y[:, d] - p[:, d])
             for m in rq2_prediction.MODELS for d in range(len(RESOURCE_NAMES))}, args.figures_dir)
    summary["rq2"] = rq2_out["results"]

    frozen = freeze_layers(args.results_dir, parts, rq1_out, rq2_out)
    summary["frozen_layer12"] = frozen
    print(f"\nLayers 1-2 frozen: {frozen}")
    forecasts = dict(zip(parts.heldout["instance_sn"], rq2_out["forecast_test"]))

    print("\nFGD pilot on the pilot block (days 23-25) ...")
    oracle = dict(zip(parts.heldout["instance_sn"], parts.heldout[RESOURCE_COLS].to_numpy(dtype=float)))
    pilot = pilot_fgd.run_pilot(parts, forecasts, frozen, oracle=oracle)
    dump_json(pilot, args.results_dir / "pilot_log.json")       # logged before RQ3 reads the evaluation block
    summary["pilot"] = pilot
    print(f"  {pilot['outcome']}")

    print("\nLayer 3 / RQ3: matched simulation runs on the evaluation block ...")
    summary["rq3"] = rq3_scheduling.run(
        parts, forecasts, args.figures_dir, seeds=args.rq3_seeds, framework_validated=pilot["validated"],
        sizing_sensitivity=[] if args.skip_sensitivity else SIZING_SENSITIVITY,
        exclude_imputed_sensitivity=not args.skip_sensitivity, n_boot=args.n_boot,
    )

    if not args.skip_sensitivity and not args.skip_rq2:
        print("\nSensitivity: Layer 2 retrained without the time-zero-imputed records (primary seed) ...")
        keep = ~parts.train["time_imputed"].to_numpy()
        sens = rq2_prediction.run(parts.train[keep], parts.heldout, rq1_out["predicted_class_train"][keep],
                                  rq1_out["predicted_class_test"], args.figures_dir / "sensitivity",
                                  seeds=[RANDOM_SEED], epochs=args.epochs, n_boot=min(args.n_boot, 2_000))
        summary["rq2_sensitivity_exclude_imputed"] = {
            "wape_primary": summary["rq2"]["metrics_primary_seed"],
            "wape_excluding_imputed": sens["results"]["metrics_primary_seed"],
            "h2a1_supported": sens["results"]["h2a1"]["supported"],
            "h2a2": {k: sens["results"]["h2a2"][k] for k in ("estimate", "ci_low", "ci_high", "supported")},
        }

    text = report.build_summary(summary["rq1"], summary["rq2"], pilot, summary["rq3"])
    print("\n" + text)
    dump_json(summary, args.results_dir / "summary.json")
    (args.results_dir / "summary.txt").write_text(text)
    print(f"Results: {args.results_dir / 'summary.json'}\nFigures: {args.figures_dir}")


if __name__ == "__main__":
    main()
