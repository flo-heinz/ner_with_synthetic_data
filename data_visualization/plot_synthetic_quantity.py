#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualize NER performance across different quantities of synthetic data.

The script compares overall precision, recall and F1-scores for the
200, 400, 600 and 800 annotations per entity category configurations
generated using the 8-shot baseline prompt.

Example usage:
    python plot_synthetic_quantity.py

    python plot_synthetic_quantity.py --output_path figures/synthetic_quantity.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt


# Number of synthetic entity annotations per category.
QUANTITIES = [200, 400, 600, 800]

# Overall evaluation scores.
F1_SCORES = [0.3220, 0.3085, 0.2657, 0.2617]
PRECISION = [0.3150, 0.2730, 0.2220, 0.2273]
RECALL = [0.3280, 0.3530, 0.3290, 0.3080]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize NER performance across synthetic data quantities."
    )

    parser.add_argument(
        "-o", "--output_path",
        type=Path,
        default=Path("synthetic_quantity.png"),
        help="Output path for the generated figure."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Create line plot.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        QUANTITIES,
        F1_SCORES,
        marker="o",
        color="tab:blue",
        linewidth=1.8,
        label="Overall F1"
    )

    ax.plot(
        QUANTITIES,
        PRECISION,
        marker="s",
        color="tab:orange",
        linewidth=1.8,
        label="Overall precision"
    )

    ax.plot(
        QUANTITIES,
        RECALL,
        marker="^",
        color="tab:green",
        linewidth=1.8,
        label="Overall recall"
    )

    # Configure axis labels.
    ax.set_xlabel(
        "Number of synthetic training examples",
        fontsize=10
    )

    ax.set_ylabel("Score", fontsize=10)

    # Configure axis limits and ticks.
    ax.set_xticks(QUANTITIES)
    ax.set_xlim(170, 830)
    ax.set_ylim(0.19, 0.39)

    ax.set_yticks([
        0.200, 0.225, 0.250, 0.275,
        0.300, 0.325, 0.350, 0.375
    ])

    ax.tick_params(axis="both", labelsize=9)

    # Configure grid and legend.
    ax.grid(
        True,
        linestyle="-",
        linewidth=0.5,
        alpha=0.3
    )

    ax.legend(
        loc="upper right",
        fontsize=9
    )

    plt.tight_layout()

    # Create the output directory if necessary.
    args.output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the figure.
    plt.savefig(
        args.output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Figure saved to: {args.output_path}")

    # Display the figure.
    plt.show()


if __name__ == "__main__":
    main()
