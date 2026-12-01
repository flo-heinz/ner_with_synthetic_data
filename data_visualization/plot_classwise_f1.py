#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualize category-specific mean F1-scores and sample standard deviations.

The script calculates mean F1-scores and sample standard deviations
(ddof=1) across evaluation blocks for one or more configurations.
The results are visualized in a horizontal error-bar plot.

F1-scores are defined directly in the script.

Example usage:
    python plot_classwise_f1.py

    python plot_classwise_f1.py --output_path figures/f1_mean_sd.png
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# F1-scores for each evaluation configuration.
EVALUATIONS = {
    "20% silver-only": {
        "biogas energy": [
            0.3590, 0.3810, 0.3243, 0.3243, 0.2791
        ],
        "biomass and biofuel": [
            0.4250, 0.4244, 0.4139, 0.4255, 0.4168
        ],
        "ecosystem service process function": [
            0.1705, 0.1681, 0.1769, 0.1567, 0.1851
        ],
        "geographical location": [
            0.4913, 0.4647, 0.4912, 0.4655, 0.4927
        ],
        "geothermal energy": [
            0.2667, 0.5333, 0.4000, 0.2667, 0.4000
        ],
        "habitat ecosystem": [
            0.4895, 0.4885, 0.4973, 0.4907, 0.5066
        ],
        "hydropower energy": [
            0.4977, 0.4727, 0.4891, 0.4521, 0.4729
        ],
        "multiple renewable energy sources": [
            0.0775, 0.0342, 0.0508, 0.0333, 0.0469
        ],
        "organism common name": [
            0.6863, 0.6927, 0.6906, 0.6979, 0.6817
        ],
        "organism scientific name": [
            0.6379, 0.6331, 0.6508, 0.6555, 0.6619
        ],
        "scientific method": [
            0.2258, 0.2315, 0.2539, 0.2396, 0.2518
        ],
        "solar photovoltaic energy": [
            0.7031, 0.6614, 0.6747, 0.6720, 0.7036
        ],
        "temporal information": [
            0.2553, 0.2496, 0.2362, 0.2424, 0.2396
        ],
        "tidal energy": [
            0.1935, 0.1765, 0.1875, 0.1765, 0.1818
        ],
        "wave energy": [
            0.2703, 0.2105, 0.1500, 0.1951, 0.2162
        ],
        "wind energy": [
            0.6631, 0.6752, 0.6703, 0.6704, 0.6452
        ],
    },

    # Additional configurations can be added here.
}


# Colors for the evaluation configurations.
COLORS = [
    "#103b70",
    "#ef7100",
    "#238447",
    "#9467bd",
    "#8c564b",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot classwise mean F1-scores and sample SDs."
    )

    parser.add_argument(
        "-o", "--output_path",
        type=Path,
        default=Path("f1_mean_sd.png"),
        help="Output path for the generated figure."
    )

    return parser.parse_args()


def calculate_statistics(f1_scores, categories):
    means = []
    stds = []
    evaluation_counts = set()

    for category in categories:
        scores = np.asarray(f1_scores[category], dtype=float)

        # Validate F1-scores.
        if scores.ndim != 1 or len(scores) < 2:
            raise ValueError(
                f"At least two F1-scores are required for {category}."
            )

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                f"Non-finite F1-scores found for {category}."
            )

        if np.any((scores < 0) | (scores > 1)):
            raise ValueError(
                f"F1-scores must be between 0 and 1: {category}"
            )

        evaluation_counts.add(len(scores))

        # Calculate arithmetic mean and sample standard deviation.
        means.append(np.mean(scores))
        stds.append(np.std(scores, ddof=1))

    if len(evaluation_counts) != 1:
        raise ValueError(
            "All categories within a configuration must contain "
            "the same number of evaluation scores."
        )

    n = evaluation_counts.pop()

    return np.array(means), np.array(stds), n


def main():
    args = parse_args()

    if not EVALUATIONS:
        raise ValueError("No evaluation configurations provided.")

    # Sort entity categories alphabetically.
    first_configuration = next(iter(EVALUATIONS.values()))
    categories = sorted(first_configuration.keys())

    if not categories:
        raise ValueError("No entity categories provided.")

    # Ensure that all configurations contain the same categories.
    for name, scores in EVALUATIONS.items():
        if set(scores.keys()) != set(categories):
            raise ValueError(
                f"Inconsistent entity categories in {name}."
            )

    y = np.arange(len(categories))
    num_configurations = len(EVALUATIONS)

    # Calculate vertical offsets for multiple configurations.
    if num_configurations == 1:
        offsets = [0]
    else:
        offsets = np.linspace(
            -0.3, 0.3, num_configurations
        )

    # Create horizontal error-bar plot.
    fig, ax = plt.subplots(figsize=(13, 8))

    # Plot each evaluation configuration.
    for i, (name, scores) in enumerate(EVALUATIONS.items()):

        means, stds, n = calculate_statistics(
            scores, categories
        )

        color = COLORS[i % len(COLORS)]

        ax.errorbar(
            means,
            y + offsets[i],
            xerr=stds,
            fmt="D",
            color=color,
            ecolor=color,
            markersize=6,
            capsize=4,
            elinewidth=1.2,
            label=f"{name} (n = {n})"
        )

        # Print category-specific statistics.
        print(f"\n{name} (n = {n})")

        for category, mean, sd in zip(
            categories, means, stds
        ):
            print(
                f"{category}: "
                f"Mean F1 = {mean:.4f}, "
                f"Sample SD = {sd:.4f}"
            )

    # Configure entity category labels.
    ax.set_yticks(y)
    ax.set_yticklabels(
        [category.replace("_", " ") for category in categories]
    )
    ax.invert_yaxis()

    # Configure the F1-score axis.
    ax.set_xlabel("F1 score", fontsize=12)
    ax.set_xlim(0, 0.8)
    ax.set_xticks(np.arange(0, 0.81, 0.1))

    ax.tick_params(axis="both", labelsize=11)

    # Configure grid and borders.
    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.7,
        alpha=0.4
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Display the legend when comparing configurations.
    if num_configurations > 1:
        ax.legend(
            loc="lower right",
            fontsize=10
        )

    plt.tight_layout()

    # Create the output directory if necessary.
    args.output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save and display the figure.
    plt.savefig(
        args.output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nFigure saved to: {args.output_path}")

    plt.show()


if __name__ == "__main__":
    main()
