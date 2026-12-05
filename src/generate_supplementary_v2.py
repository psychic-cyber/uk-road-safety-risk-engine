
"""Generate V2 benchmarking and class-imbalance figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("models/v2")
FIGURES = Path("reports/figures/v2")
DATA = Path("data/splits_v2")

FIGURES.mkdir(parents=True, exist_ok=True)


def main():
    leaderboard = pd.read_csv(
        BASE / "full_validation_leaderboard.csv"
    )

    leaderboard = leaderboard.sort_values(
        "average_precision",
        ascending=False,
    )

    labels = leaderboard["model"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.bar(
        x - width,
        leaderboard["average_precision"],
        width,
        label="Average Precision",
    )
    ax.bar(
        x,
        leaderboard["roc_auc"],
        width,
        label="ROC-AUC",
    )
    ax.bar(
        x + width,
        leaderboard["macro_f1"],
        width,
        label="Macro F1",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
    )
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title(
        "V2 Validation Benchmark Comparison\n"
        "Five Architectures and Three CatBoost Strategies"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        FIGURES / "figure6_model_comparison.png",
        dpi=300,
    )
    plt.close()

    train = pd.read_parquet(
        DATA / "train.parquet"
    )

    counts = train["binary_high_risk"].value_counts()

    majority = int(counts[0])
    minority = int(counts[1])

    # SMOTENC sampling_strategy=0.5
    resampled_minority = int(majority * 0.5)

    labels = ["Original Training", "After SMOTENC"]
    slight = [majority, majority]
    high_risk = [minority, resampled_minority]

    x = np.arange(2)
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        x - width / 2,
        slight,
        width,
        label="Slight",
    )
    ax.bar(
        x + width / 2,
        high_risk,
        width,
        label="Fatal/Serious",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Training Records")
    ax.set_title(
        "Class Distribution Before and After SMOTENC"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        FIGURES / "figure7_class_imbalance.png",
        dpi=300,
    )
    plt.close()

    print("[PASS] Figure 6 generated.")
    print("[PASS] Figure 7 generated.")


if __name__ == "__main__":
    main()
