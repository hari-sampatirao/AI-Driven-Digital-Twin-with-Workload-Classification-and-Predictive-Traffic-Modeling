"""Plain-text hypothesis summary in the chapter's decision language."""
from typing import Any


def _ci(d: dict, fmt: str = ".4f") -> str:
    return f"{d['estimate']:{fmt}} [{d['ci_low']:{fmt}}, {d['ci_high']:{fmt}}]"


def _f(x, fmt=".2f"):
    return "undefined" if x is None else f"{x:{fmt}}"


def build_summary(rq1: dict[str, Any], rq2: dict[str, Any] | None, pilot: dict | None, rq3: dict | None) -> str:
    bar = "=" * 78
    lines = [bar, "CHAPTER 3 (FINAL) HYPOTHESIS SUMMARY", bar, ""]

    h1 = rq1["h1"]
    lines += [
        "RQ1 - Structural recoverability of the CN/HN role (XGBoost, 8 request-time features)",
        "-" * 78,
        f"  Macro F1 (held-out, n={rq1['n_heldout']})       : {rq1['macro_f1']:.4f}",
        f"  Majority-class reference macro F1            : {rq1['majority_macro_f1']:.4f}",
        f"  Delta_F1 [95% moving-block CI, L={rq1['block_length_rule']['block_length']}]     : {_ci(h1)}",
        f"  H1(0) rejected: {h1['h0_rejected']} | direction: {h1['direction']} | H1(a) supported: {h1['supported']}"
        f" | robust across sensitivity set: {rq1['h1_robust']}",
        f"  .90 benchmark (descriptive) exceeded         : {rq1['benchmark_090']['exceeded']}",
        f"  Single-field rule gpu_request>0 macro F1     : {rq1['single_field_rule']['macro_f1']:.4f}"
        f" (agreement with XGBoost {rq1['single_field_rule']['agreement_with_xgboost']:.4f})",
        f"  GPU-feature ablation macro F1                : {rq1['gpu_feature_ablation']['macro_f1']:.4f}",
        f"  Retrospective (+run_time_minutes) macro F1   : {rq1['retrospective_run_time']['macro_f1']:.4f}",
        f"  Top-3 SHAP                                   : {rq1['top3_shap_features']}",
        f"  5-seed macro F1 mean/SD/CV                   : {rq1['seed_reproducibility']['mean']:.4f} / "
        f"{rq1['seed_reproducibility']['sd']:.4f} / {_f(rq1['seed_reproducibility']['cv_pct'])}%",
        "",
    ]

    if rq2 is not None:
        m = rq2["metrics_primary_seed"]
        dims = rq2["dimensions"]
        lines += [
            f"RQ2 - Forecasting skill vs persistence (primary seed {rq2['primary_seed']}; n={rq2['n_sequences']} sequences)",
            "-" * 78,
            "  WAPE %        " + "  ".join(f"{d:>8}" for d in dims),
        ]
        for name in ["persistence", "LSTM", "iTransformer"]:
            lines.append(f"  {name:<13} " + "  ".join(f"{v:8.3f}" for v in m[name]["wape"]))
        lines.append(f"  Block length (rule)                          : {rq2['block_length_rule']['block_length']}")
        h = rq2["h2a1"]
        lines.append(f"  H2a-1: {h['n_success']}/10 pairs with CI upper bound < 0 -> supported: {h['supported']}"
                     f" (robust: {h['robust']})")
        for k, v in h["pairs"].items():
            lines.append(f"     {k:<22} Delta={_ci(v, '.3f')} pp  skill={_f(v['skill'], '.3f')}  {'ok' if v['success'] else 'FAIL'}")
        h2 = rq2["h2a2"]
        lines += [
            f"  H2a-2: Delta_RDMA (LSTM - iTransformer) = {_ci(h2, '.3f')} pp",
            f"         H0 rejected: {h2['h0_rejected']} | direction: {h2['direction']} | supported: {h2['supported']}"
            f" (robust: {h2['robust']})",
            f"  Layer 3 forecaster (validation-tail WAPE)    : {rq2['layer3_forecaster']}",
            "",
        ]
    else:
        lines += ["RQ2 - skipped (--skip-rq2); RQ3 used the persistence forecast as a stand-in.", ""]

    if pilot is not None:
        lines += ["FGD pilot (A.3)", "-" * 78]
        for c in pilot["cycles"]:
            t1 = c.get("T1", {}); t2 = c.get("T2", {})
            lines.append(f"  segment {c['segment']}: passed={c['passed']}  T1 ratio={_f(t1.get('ratio'), '.3f')}"
                         f"  T2 ratio={_f(t2.get('ratio'), '.3f')}  F1={c['F1_over_allocations']['candidate']}"
                         f"  F2={c['F2_never_started']['candidate']}")
        lines += [f"  Outcome: {pilot['outcome']}", ""]

    if rq3 is not None:
        d = rq3["descriptive_vs_round_robin"]
        lines += [
            f"RQ3 - Operational efficiency ({rq3['n_runs']} matched runs; framework {rq3['framework_label']})",
            "-" * 78,
            f"  C3-U (framework utilization > every baseline in every run): {rq3['C3_U']['met']}"
            f"  (contradicted in some run: {rq3['C3_U']['contradicted']})",
            f"  C3-L (framework latency < every baseline in every run)    : {rq3['C3_L']['met']}"
            f"  (contradicted in some run: {rq3['C3_L']['contradicted']})",
        ]
        for b, v in rq3["paired_differences"].items():
            lines.append(f"    vs {b:<22} D_U mean={v['D_U']['mean']:.3f}pp (fw/base/tie runs "
                         f"{v['D_U']['runs_favor_framework']}/{v['D_U']['runs_favor_baseline']}/{v['D_U']['runs_tied']})"
                         f"   D_L mean={v['D_L']['mean']:.2f}s ({v['D_L']['runs_favor_framework']}/"
                         f"{v['D_L']['runs_favor_baseline']}/{v['D_L']['runs_tied']})")
        lines += [
            "  Descriptive vs Round-Robin (not decision criteria):",
            f"    utilization improvement : {_f(d['utilization_improvement_pct']['mean_of_defined'])}% (reference >=18%)",
            f"    latency reduction       : {_f(d['latency_reduction_pct']['mean_of_defined'])}% "
            f"(reference >=42%; undefined in {d['latency_reduction_pct']['n_undefined']} runs)",
            f"    energy-proxy reduction  : {_f(d['energy_proxy_reduction_pct']['mean_of_defined'])}% (reference ~12%)",
            "  " + rq3["note"],
        ]
    return "\n".join(lines) + "\n"
