"""Layer 3 / RQ3: operational efficiency of the integrated framework (Chapter 3, final).

Ten matched trace-driven simulation runs (seeds 42-51). Each run replays a random
four-day window starting uniformly in days 25-27 (so every window lies in the
evaluation block) under every scheduler, with the same window, pools, and forecast set.

Decision criteria are conditional, not population-level: the runs overlap and are
replicates, so no significance test or p-value is computed.
  C3-U met iff D_U(b,r) = U_framework - U_b > 0 for all 3 baselines in all 10 runs.
  C3-L met iff D_L(b,r) = L_b - L_framework > 0 for all 3 baselines in all 10 runs.
The 18% / 42% (vs Round-Robin) and ~12% energy figures are descriptive references only.
"""
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    CV_THRESHOLD, DAY_SECONDS, ENERGY_REFERENCE_PCT, FIGURES_DIR, FRAMEWORK,
    LATENCY_REFERENCE_PCT, LATENCY_UNDEFINED_BELOW_S, N_BOOTSTRAP, REACTIVE_FGD,
    RQ3_BASELINES, RQ3_SEEDS, RQ3_START_OFFSET_DAYS, RQ3_TRANSIENT_DAYS, RQ3_WINDOW_DAYS,
    SIZING_SENSITIVITY, SIZING_TARGET, UTILIZATION_REFERENCE_PCT,
)
from .bootstrap import percentile_ci
from .data import Partitions
from .eda import save_fig
from .simulator import concurrent_demand_quantile, n_nodes_for, node_capacity, simulate
from .stats_utils import summarize_replicates

SCHEDULERS = RQ3_BASELINES + [REACTIVE_FGD, FRAMEWORK]
TIE_TOLERANCE = 1e-9


def build_pools(parts: Partitions, live: pd.DataFrame, t0: float, t1: float, target: float) -> dict:
    """Homogeneous HN and CN pools sized so the 95th percentile of concurrent demand over
    [t0, t1] sits at `target` of pool capacity (on the binding dimension)."""
    full = parts.stream
    spec = {}
    for role in ("HN", "CN"):
        cap = node_capacity(parts.train, full, role)
        p95 = concurrent_demand_quantile(live[live["role"] == role], t0, t1)
        spec[role] = (cap, n_nodes_for(p95, cap, target))
    return spec


def running_at(stream: pd.DataFrame, t: float) -> pd.DataFrame:
    return stream[(stream["arrival_time"] < t) & (stream["deletion_time"] > t)]


def make_window(parts: Partitions, seed: int, exclude_imputed: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    day = parts.day_seconds
    lo, hi = RQ3_START_OFFSET_DAYS
    start = parts.heldout_start + rng.uniform(lo, hi) * day
    end = start + RQ3_WINDOW_DAYS * day
    stream = parts.stream
    if exclude_imputed:
        stream = stream[~stream["time_imputed"]]
    initial = running_at(stream, start)
    arrivals = parts.evaluation[(parts.evaluation["arrival_time"] >= start) & (parts.evaluation["arrival_time"] < end)]
    return {"seed": seed, "start": start, "end": end, "measure": start + RQ3_TRANSIENT_DAYS * day,
            "initial": initial, "arrivals": arrivals, "live": pd.concat([initial, arrivals])}


def run_window(parts, w, forecasts, target, schedulers=SCHEDULERS) -> dict:
    pools = build_pools(parts, w["live"], w["start"], w["end"], target)
    out = {}
    for s in schedulers:
        r = simulate(s, w["initial"], w["arrivals"], pools, w["start"], w["measure"], w["end"],
                     forecasts=forecasts if s == FRAMEWORK else None)
        out[s] = {
            "utilization_pct": r.utilization_pct,
            "latency_s": float(r.latencies.mean()) if len(r.latencies) else float("nan"),
            "latency_p95_s": float(np.percentile(r.latencies, 95)) if len(r.latencies) else float("nan"),
            "share_delayed": float((r.latencies > 0).mean()) if len(r.latencies) else float("nan"),
            "energy_proxy": r.energy_proxy,
            "active_hn_node_hours": r.active_node_hours,
            "over_allocations": r.over_allocations,
            "never_started": r.never_started,
        }
    return {"pools": {k: {"node_capacity": v[0].tolist(), "n_nodes": v[1]} for k, v in pools.items()},
            "n_initial": int(len(w["initial"])), "n_arrivals": int(len(w["arrivals"])), "schedulers": out}


def _pct_vs_rr(fw, rr, kind):
    if kind == "util":
        return None if rr == 0 else (fw - rr) / rr * 100
    if kind == "lat":
        return None if not np.isfinite(rr) or rr < LATENCY_UNDEFINED_BELOW_S else (rr - fw) / rr * 100
    return None if not rr else (rr - fw) / rr * 100


def decide(runs: list[dict], n_boot: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """Apply C3-U / C3-L and the descriptive summaries to a list of run outputs."""
    rng = np.random.default_rng(seed)
    U = {s: np.array([r["schedulers"][s]["utilization_pct"] for r in runs]) for s in SCHEDULERS}
    L = {s: np.array([r["schedulers"][s]["latency_s"] for r in runs]) for s in SCHEDULERS}
    E = {s: np.array([np.nan if r["schedulers"][s]["energy_proxy"] is None else r["schedulers"][s]["energy_proxy"]
                      for r in runs]) for s in SCHEDULERS}

    def paired(d):
        # Differences within floating-point noise of zero are ties, not wins: utilization is
        # summed over many piecewise intervals, so identical allocations can differ by ~1e-14.
        d = np.where(np.abs(d) < TIE_TOLERANCE, 0.0, d)
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        lo, hi = percentile_ci(d[idx].mean(axis=1))
        return {
            "by_run": d.tolist(), "mean": float(d.mean()), "median": float(np.median(d)),
            "min": float(d.min()), "max": float(d.max()),
            "runs_favor_framework": int((d > 0).sum()), "runs_favor_baseline": int((d < 0).sum()),
            "runs_tied": int((d == 0).sum()),
            "bootstrap_mean_ci": [lo, hi],
            "bootstrap_note": "conditional on treating the runs as exchangeable",
        }

    per_baseline = {}
    for b in RQ3_BASELINES:
        per_baseline[b] = {"D_U": paired(U[FRAMEWORK] - U[b]), "D_L": paired(L[b] - L[FRAMEWORK])}
    c3u = all(per_baseline[b]["D_U"]["runs_favor_framework"] == len(runs) for b in RQ3_BASELINES)
    c3l = all(per_baseline[b]["D_L"]["runs_favor_framework"] == len(runs) for b in RQ3_BASELINES)
    contradicted_u = any(per_baseline[b]["D_U"]["runs_favor_baseline"] > 0 for b in RQ3_BASELINES)
    contradicted_l = any(per_baseline[b]["D_L"]["runs_favor_baseline"] > 0 for b in RQ3_BASELINES)

    rr = "Round-Robin"
    util_imp = [_pct_vs_rr(f, r, "util") for f, r in zip(U[FRAMEWORK], U[rr])]
    lat_red = [_pct_vs_rr(f, r, "lat") for f, r in zip(L[FRAMEWORK], L[rr])]
    en_red = [_pct_vs_rr(f, r, "energy") if np.isfinite(r) else None for f, r in zip(E[FRAMEWORK], E[rr])]

    def mean_defined(xs):
        v = [x for x in xs if x is not None]
        return {"by_run": xs, "mean_of_defined": float(np.mean(v)) if v else None, "n_undefined": len(xs) - len(v)}

    return {
        "n_runs": len(runs),
        "C3_U": {"met": bool(c3u), "contradicted": bool(contradicted_u)},
        "C3_L": {"met": bool(c3l), "contradicted": bool(contradicted_l)},
        "paired_differences": per_baseline,
        "descriptive_vs_round_robin": {
            "utilization_improvement_pct": {**mean_defined(util_imp), "reference": UTILIZATION_REFERENCE_PCT},
            "latency_reduction_pct": {**mean_defined(lat_red), "reference": LATENCY_REFERENCE_PCT,
                                      "undefined_when": f"L_RR < {LATENCY_UNDEFINED_BELOW_S} s"},
            "energy_proxy_reduction_pct": {**mean_defined(en_red), "reference": ENERGY_REFERENCE_PCT,
                                           "note": "active HN node-hours per 1,000 HN arrivals; not measured energy"},
            "role": "descriptive reference points, not decision criteria",
        },
        "reproducibility": {
            s: {"utilization_pct": summarize_replicates(dict(enumerate(U[s])), CV_THRESHOLD),
                "latency_s": summarize_replicates(dict(enumerate(L[s])), CV_THRESHOLD)}
            for s in SCHEDULERS
        },
        "scheduler_means": {s: {"utilization_pct": float(U[s].mean()), "latency_s": float(np.nanmean(L[s])),
                                "energy_proxy": float(np.nanmean(E[s])) if np.isfinite(E[s]).any() else None}
                            for s in SCHEDULERS},
    }


def run(
    parts: Partitions, forecasts: dict, output_dir: Path = FIGURES_DIR, seeds: list[int] = RQ3_SEEDS,
    framework_validated: bool = True, sizing_sensitivity: list[float] = SIZING_SENSITIVITY,
    exclude_imputed_sensitivity: bool = False, n_boot: int = N_BOOTSTRAP, verbose: bool = True,
) -> dict[str, Any]:
    windows = [make_window(parts, s) for s in seeds]

    def batch(target, wins):
        out = []
        for w in wins:
            out.append({"seed": w["seed"], "start_day": parts.day(w["start"]), "end_day": parts.day(w["end"]),
                        **run_window(parts, w, forecasts, target)})
            if verbose:
                fw = out[-1]["schedulers"][FRAMEWORK]
                print(f"  run seed={w['seed']} target={target:.2f} start=day {out[-1]['start_day']:.2f}: "
                      f"framework U={fw['utilization_pct']:.1f}% L={fw['latency_s']:.1f}s")
        return out

    runs = batch(SIZING_TARGET, windows)
    primary = decide(runs, n_boot)
    sensitivity = {}
    for tgt in sizing_sensitivity:
        sensitivity[f"sizing_{tgt:.2f}"] = decide(batch(tgt, windows), n_boot)
    if exclude_imputed_sensitivity:
        sensitivity["exclude_time_zero_imputed"] = decide(
            batch(SIZING_TARGET, [make_window(parts, s, exclude_imputed=True) for s in seeds]), n_boot)

    _plots(runs, output_dir)
    return {
        "framework": FRAMEWORK,
        "framework_label": "validated" if framework_validated else "unvalidated (FGD pilot not passed)",
        "baselines": RQ3_BASELINES, "ablation": REACTIVE_FGD,
        "seeds": seeds, "sizing_target": SIZING_TARGET,
        "runs": runs, **primary,
        "sensitivity": {k: {kk: v[kk] for kk in ("C3_U", "C3_L", "scheduler_means", "descriptive_vs_round_robin")}
                        for k, v in sensitivity.items()},
        "note": "Runs use overlapping windows of one trace and are replicates; no p-values are computed.",
    }


def _plots(runs, output_dir):
    colors = {"Round-Robin": "#c53030", "First-Fit-Decreasing": "#dd6b20", "Utilization-Threshold": "#d69e2e",
              REACTIVE_FGD: "#718096", FRAMEWORK: "#2f855a"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, label in [(axes[0], "utilization_pct", "GPU utilization (%)"), (axes[1], "latency_s", "Mean queueing delay (s)")]:
        data = [[r["schedulers"][s][key] for r in runs] for s in SCHEDULERS]
        bp = ax.boxplot(data, patch_artist=True)
        ax.set_xticks(range(1, len(SCHEDULERS) + 1), SCHEDULERS, rotation=20)
        for patch, s in zip(bp["boxes"], SCHEDULERS):
            patch.set_facecolor(colors[s])
        ax.set_ylabel(label); ax.set_title(f"RQ3: {label} across {len(runs)} matched runs")
    save_fig("rq3_scheduling_comparison.png", output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    seeds = [r["seed"] for r in runs]
    for b in RQ3_BASELINES:
        du = [r["schedulers"][FRAMEWORK]["utilization_pct"] - r["schedulers"][b]["utilization_pct"] for r in runs]
        dl = [r["schedulers"][b]["latency_s"] - r["schedulers"][FRAMEWORK]["latency_s"] for r in runs]
        axes[0].plot(seeds, du, marker="o", label=b, color=colors[b])
        axes[1].plot(seeds, dl, marker="o", label=b, color=colors[b])
    for ax, t in [(axes[0], "D_U (framework - baseline), pp"), (axes[1], "D_L (baseline - framework), s")]:
        ax.axhline(0, color="black", lw=0.8); ax.set_xlabel("Run seed"); ax.set_title(t); ax.legend()
    save_fig("rq3_paired_differences.png", output_dir)
