#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualize the distribution of all and distinct entity annotations
in the gold-standard subset.

Usage:
    python plot_gold_entity_distribution.py
    python plot_gold_entity_distribution.py --output_path gold_entity_distribution.png
"""

import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
from datasets import load_from_disk


ENTITY_CATEGORIES = [
    "organism_common_name",
    "habitat_ecosystem",
    "geographical_location",
    "biomass_and_biofuel",
    "organism_scientific_name",
    "scientific_method",
    "temporal_information",
    "wind_energy",
    "solar_photovoltaic_energy",
    "hydropower_energy",
    "ecosystem_service_process_function",
    "multiple_renewable_energy_sources",
    "biogas_energy",
    "wave_energy",
    "tidal_energy",
    "geothermal_energy",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot entity distribution in the gold-standard subset."
    )

    parser.add_argument(
        "-i",
        "--input_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "gold-standard_subset",
        help="Directory containing the gold-standard subset.",
    )

    parser.add_argument(
        "-o",
        "--output_path",
        type=Path,
        default=Path("gold_entity_distribution.png"),
        help="Output path for the generated figure.",
    )

    return parser.parse_args()


def count_entities(dataset):
    entity_counts = Counter()
    distinct_entities = defaultdict(set)

    for record in dataset:
        for annotation in record["annotations"]:
            value = annotation["value"]

            entity_text = value["text"]
            labels = value["labels"]

            for label in labels:
                if label not in ENTITY_CATEGORIES:
                    continue

                entity_counts[label] += 1
                distinct_entities[label].add(entity_text)

    return entity_counts, distinct_entities


def plot_distribution(
    entity_counts,
    distinct_entities,
    output_path,
):
    categories = ENTITY_CATEGORIES

    all_counts = [
        entity_counts[category]
        for category in categories
    ]

    distinct_counts = [
        len(distinct_entities[category])
        for category in categories
    ]

    x = np.arange(len(categories))
    width = 0.4

    fig, ax = plt.subplots(figsize=(16, 8))

    ax.bar(
        x - width / 2,
        all_counts,
        width,
        label="All Entities",
        color="tab:blue",
    )

    ax.bar(
        x + width / 2,
        distinct_counts,
        width,
        label="Different Entities",
        color="tab:orange",
    )

    ax.set_title(
        "Gold-standard subset: all entities and different entities",
        fontsize=11,
    )

    ax.set_ylabel("Count", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(
        categories,
        rotation=45,
        ha="right",
        fontsize=8,
    )

    ax.tick_params(axis="y", labelsize=8)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(fontsize=8)
    ax.margins(x=0.015)

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Figure saved to: {output_path}")

    plt.show()


def main():
    args = parse_args()

    dataset = load_from_disk(str(args.input_dir))

    entity_counts, distinct_entities = count_entities(dataset)

    print("\nEntity distribution:\n")

    for category in ENTITY_CATEGORIES:
        print(
            f"{category}: "
            f"{entity_counts[category]} total, "
            f"{len(distinct_entities[category])} distinct"
        )

    print(f"\nTotal annotations: {sum(entity_counts.values())}")

    plot_distribution(
        entity_counts,
        distinct_entities,
        args.output_path,
    )


if __name__ == "__main__":
    main()