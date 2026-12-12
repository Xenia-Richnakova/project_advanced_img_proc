"""Generate minimalist comparison charts from evaluate_gt.py text summaries.

Example
-------
    python plot_comparison.py \
        --files results_alg1_params_2.txt results_alg2_params_2.txt results_alg3_params.txt \
        --labels "Config 1 (Baseline)" "Config 2 (Tuned)" "Config 3 (Recall)" \
        --output parameter_comparison.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


METRIC_PATTERNS = {
    "Global Binary IoU": r"Global Binary IoU\s*:\s*([\d.]+)",
    "Mean Image IoU": r"Mean Per-Image IoU\s*:\s*([\d.]+)",
    "Matched Inst. IoU": r"Mean Matched Instance IoU\s*:\s*([\d.]+)",
    "mAP@0.50": r"Mask mAP@0\.50\s*:\s*([\d.]+)",
    "mAP@0.75": r"Mask mAP@0\.75\s*:\s*([\d.]+)",
    "mAP@[.50:.95]": r"Mask mAP@\[0\.50:0\.95\]\s*:\s*([\d.]+)",
    "Muffin PixAcc": r"Pixel Accuracy \(muffin\)\s*:\s*([\d.]+)",
    "Exact-Count Acc": r"Exact-Count Accuracy\s*:\s*([\d.]+)",
    "Count MAE": r"Count MAE \(berries/img\)\s*:\s*([\d.]+)",
}

PALETTE = ["#94A3B8", "#2563EB", "#0D9488", "#D97706", "#DC2626"]


def parse_results_file(path: Path) -> Dict[str, float]:
    """Parse metrics printed by evaluate_gt.py from a text file."""
    text = path.read_text(encoding="utf-8")
    metrics: Dict[str, float] = {}
    for key, pattern in METRIC_PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            metrics[key] = float(match.group(1))

    prf = re.search(
        r"Instance P / R / F1 \(@\.50\)\s*:\s*([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)",
        text,
    )
    if prf:
        metrics["Precision@0.50"] = float(prf.group(1))
        metrics["Recall@0.50"] = float(prf.group(2))
        metrics["F1@0.50"] = float(prf.group(3))

    if not metrics:
        raise ValueError(f"Could not parse any evaluation metrics from {path}")
    return metrics


def draw_grouped_bars(
    ax: plt.Axes,
    runs: List[Tuple[str, Dict[str, float]]],
    metric_keys: List[str],
    x_labels: List[str],
    title: str,
    ylabel: str,
    ylim: Tuple[float, float],
) -> None:
    x = np.arange(len(metric_keys))
    n_runs = len(runs)
    group_width = 0.78
    bar_width = group_width / max(n_runs, 1)
    offsets = (np.arange(n_runs) - (n_runs - 1) / 2.0) * bar_width

    for idx, (label, metrics) in enumerate(runs):
        vals = [metrics[k] for k in metric_keys]
        color = PALETTE[idx % len(PALETTE)]
        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=bar_width * 0.90,
            label=label,
            color=color,
            edgecolor="none",
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + (ylim[1] - ylim[0]) * 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_comparison(
    runs: List[Tuple[str, Dict[str, float]]],
    output_path: Path,
    title: str,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10,
        }
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.25, 1.45, 0.90]}
    )

    draw_grouped_bars(
        axes[0],
        runs,
        ["Global Binary IoU", "Mean Image IoU", "Matched Inst. IoU", "Muffin PixAcc"],
        ["Global\nIoU", "Mean\nImage IoU", "Matched\nInst. IoU", "Muffin\nPixAcc"],
        title="Segmentation Quality",
        ylabel="Score (0–1)",
        ylim=(0.0, 1.05),
    )

    draw_grouped_bars(
        axes[1],
        runs,
        ["mAP@0.50", "mAP@[.50:.95]", "Precision@0.50", "Recall@0.50", "F1@0.50"],
        ["mAP\n@0.50", "mAP\n@[.50:.95]", "Precision\n@0.50", "Recall\n@0.50", "F1\n@0.50"],
        title="Instance Detection",
        ylabel="Score (0–1)",
        ylim=(0.0, 0.95),
    )

    max_mae = max(m["Count MAE"] for _, m in runs)
    draw_grouped_bars(
        axes[2],
        runs,
        ["Exact-Count Acc", "Count MAE"],
        ["Exact-Count Acc\n(higher ↑)", "Count MAE\n(lower ↓)"],
        title="Counting Performance",
        ylabel="Ratio / Berries per Muffin",
        ylim=(0.0, max(1.25, max_mae * 1.18)),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(runs),
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.97),
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", color="#0F172A", y=1.04)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved comparison graph to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot comparison bars from result text files.")
    parser.add_argument("--files", type=Path, nargs="+", required=True, help="Result .txt files")
    parser.add_argument("--labels", nargs="+", default=None, help="Legend labels (same count as --files)")
    parser.add_argument("--output", type=Path, default=Path("parameter_comparison.png"))
    parser.add_argument(
        "--title",
        default="Parameter Configuration Comparison (41 Ground-Truth Muffins)",
    )
    args = parser.parse_args()

    labels = args.labels or [p.stem for p in args.files]
    if len(labels) != len(args.files):
        raise SystemExit("Number of --labels must match number of --files")

    runs = [(lbl, parse_results_file(path)) for lbl, path in zip(labels, args.files)]
    plot_comparison(runs, args.output, args.title)


if __name__ == "__main__":
    main()