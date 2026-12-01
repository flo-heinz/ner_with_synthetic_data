#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze and visualize the entity distribution of the silver-annotated subset.

The script loads JSONL-formatted annotations and creates a grouped bar
chart showing total and distinct entity counts across the 16 predefined
entity categories, sorted by total count. Distinct expressions are
counted case-sensitively.

Example usage:
    python plot_entity_distribution.py

    python plot_entity_distribution.py --input_dir engage-ft-auto-preprocessed_raw_data

    python plot_entity_distribution.py --input_dir engage-ft-auto-preprocessed_raw_data --output_path figures/silver_entity_distribution.png
"""

import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt


# Predefined entity categories.
ALLOWED_LABELS = {
    "biogas_energy",
    "biomass_and_biofuel",
    "ecosystem_service_process_function",
    "geographical_location",
    "geothermal_energy",
    "habitat_ecosystem",
    "hydropower_energy",
    "multiple_renewable_energy_sources",
    "organism_common_name",
    "organism_scientific_name",
    "scientific_method",
    "solar_photovoltaic_energy",
    "temporal_information",
    "tidal_energy",
    "wave_energy",
    "wind_energy",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize total and distinct entity counts per category."
        )
    )

    parser.add_argument(
        "-i", "--input_dir",
        type=Path,
        default=Path("engage-ft-auto-preprocessed_raw_data"),
        help="Directory containing the JSONL-formatted .json files."
    )

    parser.add_argument(
        "-o", "--output_path",
        type=Path,
        default=Path("silver_entity_distribution.png"),
        help="Output path for the generated figure."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = args.input_dir
    output_path = args.output_path

    # Validate the input directory.
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    json_files = sorted(input_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in {input_dir}"
        )

    # Initialize entity counters.
    all_entities = Counter()
    unique_entities = defaultdict(set)

    # Read all JSON Lines files.
    for file_path in json_files:
        with file_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)

                for entity in record.get("entities", []):
                    label = entity["label"]
                    text = entity["text"]

                    # Exclude non-target entity categories.
                    if label not in ALLOWED_LABELS:
                        continue

                    # Count all entity annotations.
                    all_entities[label] += 1

                    # Collect distinct entity expressions.
                    unique_entities[label].add(text)

    # Calculate distinct entity counts.
    distinct_entities = {
        label: len(expressions)
        for label, expressions in unique_entities.items()
    }

    # Exclude empty categories and sort by total annotation count.
    categories = sorted(
        [
            label for label in all_entities
            if all_entities[label] > 0
        ],
        key=all_entities.get,
        reverse=True
    )

    if not categories:
        raise ValueError("No target entity annotations found.")

    total_counts = [all_entities[c] for c in categories]
    distinct_counts = [distinct_entities[c] for c in categories]

    # Print entity statistics.
    print(f"Input directory: {input_dir}")
    print(f"Number of files: {len(json_files)}\n")

    for category in categories:
        print(
            f"{category}: "
            f"Total = {all_entities[category]}, "
            f"Distinct = {distinct_entities[category]}"
        )

    print(f"\nTotal annotations: {sum(total_counts)}")
    print(
        "Sum of category-specific distinct expressions: "
        f"{sum(distinct_counts)}"
    )

    # Create grouped bar chart.
    x = np.arange(len(categories))
    width = 0.4

    fig, ax = plt.subplots(figsize=(16, 8))

    ax.bar(
        x - width / 2,
        total_counts,
        width,
        label="All Entities",
        color="tab:blue"
    )

    ax.bar(
        x + width / 2,
        distinct_counts,
        width,
        label="Different Entities",
        color="tab:orange"
    )

    # Configure title and axis labels.
    ax.set_title(
        "Automatically annotated subset: "
        "all and different entities by category",
        fontsize=11
    )

    ax.set_xlabel("Entity category", fontsize=9)
    ax.set_ylabel("Number of entities", fontsize=9)

    # Configure tick labels.
    ax.set_xticks(x)
    ax.set_xticklabels(
        categories,
        rotation=45,
        ha="right",
        fontsize=8
    )

    ax.tick_params(axis="y", labelsize=8)

    # Configure grid and legend.
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.3
    )

    ax.legend(fontsize=8)
    ax.margins(x=0.015)
    ax.set_ylim(bottom=0)

    plt.tight_layout()

    # Create the output directory if necessary.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the figure.
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nFigure saved to: {output_path}")

    # Display the figure.
    plt.show()


if __name__ == "__main__":
    main()