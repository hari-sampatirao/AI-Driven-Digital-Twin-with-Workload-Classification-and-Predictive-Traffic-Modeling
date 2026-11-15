"""Small descriptive helpers shared across layers."""
import hashlib
import json
from pathlib import Path

import numpy as np


def coefficient_of_variation(values) -> float | None:
    """SD / |mean| x 100 (sample SD); undefined (None) when the mean is zero."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if len(v) < 2:
        return None
    if mean == 0:
        return None
    return float(v.std(ddof=1) / abs(mean) * 100)


def summarize_replicates(by_seed: dict, cv_threshold: float) -> dict:
    """Mean, SD, CV across seeds/runs, with the study-defined CV < threshold flag."""
    vals = np.asarray(list(by_seed.values()), dtype=float)
    cv = coefficient_of_variation(vals)
    return {
        "by_seed": {str(k): float(v) for k, v in by_seed.items()},
        "mean": float(vals.mean()),
        "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "cv_pct": cv,
        "cv_below_threshold": None if cv is None else bool(cv < cv_threshold),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_jsonable(obj):
    """Recursively convert numpy types so results can be json.dumps'd."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2, default=str))
