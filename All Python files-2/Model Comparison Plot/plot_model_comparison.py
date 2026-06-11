#!/usr/bin/env python3
"""
Grouped bar chart: test accuracy and macro-F1 across CNN architectures (3-class).

Output: figures/model comparison grouped bar.pdf
         figures/model comparison grouped bar.jpg
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "figures"
OUT_STEM = "model comparison grouped bar"
OUT_PDF = OUT_DIR / f"{OUT_STEM}.pdf"
OUT_JPG = OUT_DIR / f"{OUT_STEM}.jpg"

# (display name, test accuracy, macro F1) — 3-class superclass
MODELS: list[tuple[str, float, float]] = [
    ("Simple CNN", 0.8227, 0.8131),
    ("Deeper CNN", 0.8507, 0.8432),
    ("EfficientNet-B0", 0.8757, 0.8686),
    ("DenseNet-121", 0.8186, 0.8114),
    ("ResNet-18", 0.8865, 0.8796),
]


def plot_comparison() -> plt.Figure:
    names = [m[0] for m in MODELS]
    acc = np.array([m[1] for m in MODELS])
    f1 = np.array([m[2] for m in MODELS])
    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)

    bars_acc = ax.bar(
        x - width / 2, acc, width, label="Accuracy", color="#4C72B0", edgecolor="white", linewidth=0.6
    )
    bars_f1 = ax.bar(
        x + width / 2, f1, width, label="Macro F1", color="#DD8452", edgecolor="white", linewidth=0.6
    )

    for bars in (bars_acc, bars_f1):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Test score")
    ax.set_ylim(0, 1.06)
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_title("Architecture comparison — accuracy and macro-F1 (test set)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)

    return fig


def main() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plot_comparison()
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_JPG, bbox_inches="tight", format="jpeg", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved → {OUT_PDF}")
    print(f"Saved → {OUT_JPG}")


if __name__ == "__main__":
    main()
