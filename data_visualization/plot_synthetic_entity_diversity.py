#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare the lexical diversity of baseline and guideline-informed synthetic data.

The script counts distinct entity expressions in the 6-shot, 8-shot and
10-shot configurations after lowercasing and removing surrounding whitespace.
The results are visualized in a line plot.

The input directory must contain the subfolders base_prompt and with_guidelines.

Example usage:
    python plot_synthetic_entity_diversity.py --input_dir synthetic_data

    python plot_synthetic_entity_diversity.py --input_dir synthetic_data --output_path figures/synthetic_entity_diversity.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


# Number of in-context reference examples.
SHOTS = [6, 8, 10]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare distinct synthetic entity expressions."
    )

    parser.add_argument(
        "-i", "--input_dir",
        type=Path,
        default=Path("."),
        help=(
            "Directory containing the base_prompt "
            "and with_guidelines subfolders."
        )
    )

    parser.add_argument(
        "-o", "--output_path",
        type=Path,
        default=Path("synthetic_entity_diversity.png"),
        help="Output path for the generated figure."
    )

    return parser.parse_args()


def count_distinct_entities(file_path):
    # Validate the input file.
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {file_path}"
        )

    # Load synthetic examples.
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    distinct_entities = set()
    total_entities = 0

    # Collect normalized entity expressions.
    for record in data:
        for entity in record.get("entities", []):
            text = entity["text"].strip().lower()

            distinct_entities.add(text)
            total_entities += 1

    # Print entity statistics.
    print(
        f"{file_path.name}: "
        f"Total = {total_entities}, "
        f"Distinct = {len(distinct_entities)}"
    )

    return len(distinct_entities)


def main():
    args = parse_args()

    # Define input subdirectories.
    baseline_dir = args.input_dir / "base_prompt"
    guideline_dir = args.input_dir / "with_guidelines"

    # Validate input directories.
    for directory in [baseline_dir, guideline_dir]:
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Input directory does not exist: {directory}"
            )

    baseline_counts = []
    guideline_counts = []

    # Calculate distinct entity counts for each configuration.
    for shots in SHOTS:
        baseline_path = (
            baseline_dir /
            f"synthesized_data_{shots}shot_250_base_prompt.json"
        )

        guideline_path = (
            guideline_dir /
            f"synthesized_data_{shots}shot_250_guidelines.json"
        )

        baseline_counts.append(
            count_distinct_entities(baseline_path)
        )

        guideline_counts.append(
            count_distinct_entities(guideline_path)
        )

    # Create line plot.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        SHOTS,
        baseline_counts,
        marker="o",
        color="tab:blue",
        linewidth=1.8,
        label="Baseline prompt"
    )

    ax.plot(
        SHOTS,
        guideline_counts,
        marker="s",
        color="tab:orange",
        linewidth=1.8,
        label="Expert-guideline prompt"
    )

    # Add numerical labels above the baseline markers.
    for x, y in zip(SHOTS, baseline_counts):
        ax.annotate(
            f"{y:,}",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    # Add numerical labels below the guideline markers.
    for x, y in zip(SHOTS, guideline_counts):
        ax.annotate(
            f"{y:,}",
            (x, y),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    # Configure axis labels.
    ax.set_xlabel(
        "Number of in-context reference examples",
        fontsize=10
    )

    ax.set_ylabel(
        "Distinct entity expressions",
        fontsize=10
    )

    # Configure axis limits and ticks.
    ax.set_xticks(SHOTS)
    ax.set_xlim(5.5, 10.5)
    ax.set_ylim(2060, 2285)
    ax.set_yticks(range(2075, 2276, 25))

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

    print(f"\nFigure saved to: {args.output_path}")

    # Display the figure.
    plt.show()


if __name__ == "__main__":
    main()
