from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES_DIR


def save_fig(name: str, output_dir: Path = FIGURES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_resource_distributions(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> Path:
    plot_cols = ["cpu_request", "gpu_request", "rdma_request", "memory_request", "disk_request", "run_time_hours"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    labels = {0: "CN (General Compute)", 1: "HN (Heterogeneous GPU)"}
    for ax, col in zip(axes, plot_cols):
        for cls, grp in df.groupby("workload_class"):
            ax.hist(grp[col].clip(upper=grp[col].quantile(0.95)), bins=40, alpha=0.6, label=labels[cls], density=True)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    return save_fig("eda_resource_distributions.png", output_dir)
