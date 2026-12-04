#!/usr/bin/env python3

import csv
import glob
import os
import math
import argparse
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# COMMAND-LINE ARGUMENTS
# ==================================================

parser = argparse.ArgumentParser(
    description="Analyze and plot robot navigation experiment results."
)

parser.add_argument(
    "--dir",
    required=True,
    help="Directory containing experiment CSV files."
)

parser.add_argument(
    "--out",
    required=True,
    help="Output directory or PNG filename."
)

args = parser.parse_args()

RESULTS_DIR = os.path.abspath(os.path.expanduser(args.dir))
OUTPUT_PATH = os.path.abspath(os.path.expanduser(args.out))

# If --out is a PNG filename, use its parent directory.
if OUTPUT_PATH.lower().endswith(".png"):
    MEDIA_DIR = os.path.dirname(OUTPUT_PATH)
    os.makedirs(MEDIA_DIR, exist_ok=True)
else:
    MEDIA_DIR = OUTPUT_PATH
    os.makedirs(MEDIA_DIR, exist_ok=True)


# ==================================================
# DISCOVER CSV FILES
# ==================================================

files = sorted(
    glob.glob(os.path.join(RESULTS_DIR, "**", "*.csv"), recursive=True)
)

REQUIRED = {
    "label",
    "completed_laps",
    "total_distance_m",
    "run_duration_wall_s",
    "total_collisions",
    "status"
}

print("=" * 70)
print("ROBOT NAVIGATION - EXPERIMENT ANALYSIS")
print("=" * 70)

print(f"Results directory: {RESULTS_DIR}")
print(f"Output directory:  {MEDIA_DIR}")
print(f"CSV files discovered: {len(files)}")

if not os.path.isdir(RESULTS_DIR):
    raise SystemExit(f"ERROR: Results directory does not exist: {RESULTS_DIR}")

if not files:
    raise SystemExit("ERROR: No CSV files found in the specified directory.")


# ==================================================
# READ EXPERIMENT RECORDS
# ==================================================

attempts = []

for path in files:

    filename = os.path.relpath(path, RESULTS_DIR)

    try:
        with open(path, "r", newline="", encoding="utf-8-sig") as f:

            reader = csv.DictReader(f)

            if not reader.fieldnames:
                print(f"SKIPPED (empty CSV): {filename}")
                continue

            # Normalize column names.
            reader.fieldnames = [
                c.strip() if c else c
                for c in reader.fieldnames
            ]

            columns = set(reader.fieldnames)

            if not REQUIRED.issubset(columns):
                print(f"SKIPPED (incompatible headers): {filename}")
                continue

            for row in reader:

                try:

                    def number(column):
                        value = row.get(column, "")

                        if value is None or value.strip() == "":
                            return None

                        value = float(value)

                        return value if math.isfinite(value) else None

                    record = {
                        "label": (row.get("label") or "").strip(),
                        "completed_laps": number("completed_laps"),
                        "distance": number("total_distance_m"),
                        "duration": number("run_duration_wall_s"),
                        "partial_distance": number("partial_lap_distance_m"),
                        "collisions": number("total_collisions"),
                        "min_range": number("run_min_lidar_range_m"),
                        "status": (row.get("status") or "").strip(),
                        "track": (row.get("track") or "").strip(),
                        "source": filename
                    }

                    if record["label"]:
                        attempts.append(record)

                except (ValueError, TypeError, KeyError) as error:
                    print(f"Invalid row in {filename}: {error}")

    except (OSError, csv.Error, UnicodeError) as error:
        print(f"ERROR reading {filename}: {error}")


if not attempts:
    raise SystemExit(
        "No compatible experiment records found. "
        "Check the CSV headers."
    )


# ==================================================
# GROUP BY CONFIGURATION
# ==================================================

grouped = defaultdict(list)

for attempt in attempts:
    grouped[attempt["label"]].append(attempt)

labels = sorted(grouped.keys())

print("\nEXPERIMENT RECORDS")
print("-" * 70)

for label in labels:

    runs = grouped[label]

    print(f"\n{label}")

    for i, run in enumerate(runs, 1):

        print(
            f" Attempt {i}: "
            f"Distance={run['distance']} m | "
            f"Laps={run['completed_laps']} | "
            f"Collisions={run['collisions']} | "
            f"Status={run['status']} | "
            f"File={run['source']}"
        )


# ==================================================
# PLOTTING FUNCTION
# ==================================================

def create_attempt_plot(
    metric,
    ylabel,
    title,
    filename,
    marker="o"
):

    fig, ax = plt.subplots(
        figsize=(max(12, len(labels) * 1.2), 7)
    )

    for i, label in enumerate(labels):

        runs = grouped[label]

        values = [
            run[metric]
            for run in runs
            if run[metric] is not None
        ]

        if not values:
            continue

        positions = [
            i + (j - (len(values) - 1) / 2) * 0.08
            for j in range(len(values))
        ]

        ax.scatter(
            positions,
            values,
            s=75,
            marker=marker,
            label=label if len(labels) == 1 else None
        )

        mean_value = sum(values) / len(values)

        ax.hlines(
            mean_value,
            i - 0.25,
            i + 0.25,
            linewidth=2
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=50, ha="right")

    ax.set_xlabel("Experimental configuration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()

    output = os.path.join(MEDIA_DIR, filename)

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"GRAPH CREATED: {output}")


# ==================================================
# GENERATE GRAPHS
# ==================================================

graphs = [
    (
        "distance",
        "Total distance travelled (m)",
        "Navigation Performance: Total Distance",
        "total_distance_comparison.png",
        "o"
    ),
    (
        "completed_laps",
        "Completed laps",
        "Navigation Performance: Completed Laps",
        "completed_laps_comparison.png",
        "s"
    ),
    (
        "collisions",
        "Total collisions",
        "Safety Evaluation: Collision Count",
        "collision_comparison.png",
        "^"
    ),
    (
        "duration",
        "Run duration (seconds)",
        "Experimental Run Duration",
        "run_duration_comparison.png",
        "D"
    ),
    (
        "min_range",
        "Minimum LiDAR range (m)",
        "Minimum LiDAR Range During Navigation",
        "minimum_lidar_range_comparison.png",
        "v"
    )
]

for metric, ylabel, title, filename, marker in graphs:

    create_attempt_plot(
        metric,
        ylabel,
        title,
        filename,
        marker
    )


# ==================================================
# SUMMARY REPORT
# ==================================================

print("\n")
print("=" * 85)
print("EXPERIMENT SUMMARY")
print("=" * 85)

for label in labels:

    runs = grouped[label]

    def average(metric):

        values = [
            r[metric]
            for r in runs
            if r[metric] is not None
        ]

        return sum(values) / len(values) if values else None

    completed = sum(
        1 for r in runs
        if r["completed_laps"] is not None
        and r["completed_laps"] > 0
    )

    failed = sum(
        1 for r in runs
        if r["status"].lower() != "completed"
    )

    print(f"\nConfiguration: {label}")
    print(f"Attempts: {len(runs)}")
    print(f"Attempts with completed laps: {completed}")
    print(f"Attempts not marked completed: {failed}")

    for metric, name in [
        ("distance", "Mean distance (m)"),
        ("completed_laps", "Mean completed laps"),
        ("duration", "Mean duration (s)"),
        ("collisions", "Mean collisions"),
        ("min_range", "Mean minimum LiDAR range (m)")
    ]:

        value = average(metric)

        if value is not None:
            print(f"{name}: {value:.3f}")
        else:
            print(f"{name}: N/A")


print("\n" + "=" * 70)
print(f"Total CSV files discovered: {len(files)}")
print(f"Total recorded attempts: {len(attempts)}")
print(f"Configurations: {len(labels)}")
print(f"Output directory: {MEDIA_DIR}")
print("Analysis complete.")
print("=" * 70)
