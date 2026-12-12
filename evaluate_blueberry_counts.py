"""Compare detected blueberry counts with counts encoded in image filenames.

For example, ``79_4.jpg`` means that the ground-truth count is 4.  The script
compares that value with the ``detected_count`` column in
``results/blueberry_counts.csv``.

Run from the project directory::

    python evaluate_blueberry_counts.py
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import List, Tuple


FILENAME_COUNT = re.compile(r"^\d+_(\d+)\.jpg$", re.IGNORECASE)
Comparison = Tuple[str, int, int]


def read_comparisons(csv_path: Path) -> List[Comparison]:
    """Read filename counts and detector counts from the results CSV."""
    comparisons: List[Comparison] = []
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"image", "detected_count"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain image and detected_count columns")

        for row in reader:
            image_name = row["image"]
            match = FILENAME_COUNT.match(image_name)
            if match is None:
                raise ValueError(
                    f"Cannot read ground-truth count from filename: {image_name}"
                )
            comparisons.append(
                (image_name, int(match.group(1)), int(row["detected_count"]))
            )
    return comparisons


def print_report(comparisons: List[Comparison]) -> None:
    """Print exact matches and count-based evaluation metrics."""
    if not comparisons:
        raise ValueError("CSV contains no image rows")

    exact_matches = sum(expected == detected for _, expected, detected in comparisons)
    absolute_errors = [abs(expected - detected) for _, expected, detected in comparisons]
    overcounts = sum(detected > expected for _, expected, detected in comparisons)
    undercounts = sum(detected < expected for _, expected, detected in comparisons)

    print(f"Images evaluated: {len(comparisons)}")
    print(f"Exact matches: {exact_matches}")
    print(f"Exact-match accuracy: {exact_matches / len(comparisons):.3f}")
    print(f"Success percentage: {100.0 * exact_matches / len(comparisons):.1f}%")
    print(f"Mean absolute error: {sum(absolute_errors) / len(absolute_errors):.3f}")
    print(f"Total absolute error: {sum(absolute_errors)}")
    print(f"Overcounted images: {overcounts}")
    print(f"Undercounted images: {undercounts}")

    mismatches = [
        (name, expected, detected)
        for name, expected, detected in comparisons
        if expected != detected
    ]
    if mismatches:
        print("\nMismatches:")
        print("image\texpected\tdetected\terror")
        for name, expected, detected in mismatches:
            print(f"{name}\t{expected}\t{detected}\t{detected - expected:+d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare detected counts with counts encoded in filenames."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path("results/blueberry_counts.csv"),
    )
    args = parser.parse_args()
    if not args.csv_path.is_file():
        raise SystemExit(f"CSV file does not exist: {args.csv_path}")
    try:
        print_report(read_comparisons(args.csv_path))
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
