"""Generate minimalist comparison chart for the best run of Alg 1 vs. Alg 2."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_metrics(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    patterns = {
        "Global Binary IoU": r"Global Binary IoU\s*:\s*([\d.]+)",
        "Mean Image IoU": r"Mean Per-Image IoU\s*:\s*([\d.]+)",
        "Matched Inst. IoU": r"Mean Matched Instance IoU\s*:\s*([\d.]+)",
        "mAP@0.50": r"Mask mAP@0\.50\s*:\s*([\d.]+)",
        "mAP@0.75": r"Mask mAP@0\.75\s*:\s*([\d.]+)",
        "mAP@[.50:.95]": r"Mask mAP@\[0\.50:0\.95\]\s*:\s*([\d.]+)",
        "Full-Img PixAcc": r"Pixel Accuracy \(full img\)\s*:\s*([\d.]+)",
        "Exact-Count Acc": r"Exact-Count Accuracy\s*:\s*([\d.]+)",
        "Count MAE": r"Count MAE \(berries/img\)\s*:\s*([\d.]+)",
    }
    m = {k: float(res.group(1)) for k, pat in patterns.items() if (res := re.search(pat, text))}
    prf = re.search(
        r"Instance P / R / F1 \(@\.50\)\s*:\s*([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)",
        text,
    )
    if prf:
        m["Precision@0.50"] = float(prf.group(1))
        m["Recall@0.50"] = float(prf.group(2))
        m["F1@0.50"] = float(prf.group(3))
    return m


def main() -> None:
    runs = [
        ("Alg 1 (Best): CIELAB Thresholding", parse_metrics(Path("evaluation/Algorithm1/results_alg1_params_2.txt"))),
        ("Alg 2 (Best): SLIC + K-Means + Watershed", parse_metrics(Path("evaluation/Algorithm2/results_alg2_params_3.txt"))),
    ]

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10,
        }
    )

    colors = ["#64748B", "#0D9488"]
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 5.1), gridspec_kw={"width_ratios": [1.15, 1.75, 0.85]}
    )

    def draw_panel(ax, keys, xlabels, title, ylabel, ylim):
        x = np.arange(len(keys))
        width = 0.36
        offsets = [-width / 2, width / 2]

        for idx, ((label, metrics), color) in enumerate(zip(runs, colors)):
            vals = [metrics[k] for k in keys]
            bars = ax.bar(
                x + offsets[idx],
                vals,
                width=width * 0.90,
                label=label,
                color=color,
                edgecolor="none",
                zorder=3,
            )
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + (ylim[1] - ylim[0]) * 0.018,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    color="#0F172A",
                    fontweight="bold" if idx == 1 else "normal",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.8, color="#1E293B")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    draw_panel(
        axes[0],
        ["Global Binary IoU", "Mean Image IoU", "Matched Inst. IoU", "Full-Img PixAcc"],
        ["Global\nIoU", "Mean\nImage IoU", "Matched\nInst. IoU", "Full-Img\nPixAcc"],
        "Segmentation Quality",
        "Score (0–1)",
        ylim=(0.0, 1.08),
    )
    draw_panel(
        axes[1],
        ["mAP@0.50", "mAP@0.75", "mAP@[.50:.95]", "Precision@0.50", "Recall@0.50", "F1@0.50"],
        ["mAP\n@0.50", "mAP\n@0.75", "mAP\n@[.50:.95]", "Precision\n@0.50", "Recall\n@0.50", "F1\n@0.50"],
        "Instance Detection & Localization",
        "Score (0–1)",
        ylim=(0.0, 0.95),
    )
    draw_panel(
        axes[2],
        ["Exact-Count Acc", "Count MAE"],
        ["Exact-Count Acc\n(higher ↑)", "Count MAE\n(lower ↓)"],
        "Counting Performance",
        "Ratio / Berries per Muffin",
        ylim=(0.0, 1.15),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(
        "Algorithm 1 vs. Algorithm 2 — Best Parameter Configurations (41 Ground-Truth Muffins)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=1.03,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig("alg1_vs_alg2_best.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()