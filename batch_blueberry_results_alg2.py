"""Batch blueberry detection using Algorithm 2.

Only images in ``input`` whose exact filenames also exist in ``match_folder``
are processed.  By default this means images from ``dataset_updated`` that
also have a ground-truth image in ``gt_images``.

Example::

    .venv/bin/python batch_blueberry_results_alg2.py --no-viewer
"""

from __future__ import annotations
import time
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import napari
import numpy as np
from qtpy.QtWidgets import QApplication

from ALG2_blueberry_detector import (
    SlicDetectionResult,
    SlicKMeansBlueberryDetector,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class ProcessedImage:
    path: Path
    result: SlicDetectionResult
    annotated: np.ndarray


def make_segmentation_overlay(
    result: SlicDetectionResult, opacity: float = 0.25
) -> np.ndarray:
    """Tint segmented blueberry pixels cyan, matching the Algorithm 1 output."""
    annotated = SlicKMeansBlueberryDetector.annotate(result)
    color_layer = np.zeros_like(annotated)
    color_layer[:, :, 1] = 255
    color_layer[:, :, 2] = 255
    blended = cv2.addWeighted(annotated, 1.0 - opacity, color_layer, opacity, 0)
    segmented = result.mask > 0
    output = annotated.copy()
    output[segmented] = blended[segmented]
    return output


def image_paths(input_folder: Path, match_folder: Path) -> List[Path]:
    """Return input images whose exact names also exist in match_folder."""
    match_names = {
        path.name
        for path in match_folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    return sorted(
        (
            path
            for path in input_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and path.name in match_names
        ),
        key=lambda path: path.name.lower(),
    )


def process_images(
    input_folder: Path,
    match_folder: Path,
    output_folder: Path,
    opacity: float,
) -> List[ProcessedImage]:
    """Detect matching images, save annotated results, and write a CSV."""
    output_folder.mkdir(parents=True, exist_ok=True)
    processed: List[ProcessedImage] = []
    csv_path = output_folder / "blueberry_counts_alg2.csv"
    detector = SlicKMeansBlueberryDetector()

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image", "detected_count"])

        for path in image_paths(input_folder, match_folder):
            result = detector.detect_file(path)
            annotated = make_segmentation_overlay(result, opacity)
            output_path = output_folder / path.name
            success = cv2.imwrite(
                str(output_path),
                cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
            )
            if not success:
                raise OSError(f"Could not save result image: {output_path}")

            writer.writerow([path.name, result.count])
            processed.append(ProcessedImage(path, result, annotated))
            print(f"{path.name}: {result.count} blueberries -> {output_path}")

    print(f"CSV written to {csv_path}")
    return processed


def show_results(processed: List[ProcessedImage]) -> None:
    """Open processed images and Algorithm 2 layers in Napari."""
    if not processed:
        return

    viewer = napari.Viewer(title="Blueberry batch results — Algorithm 2")
    for index, item in enumerate(processed):
        visible = index == 0
        viewer.add_image(
            item.result.image,
            name=f"{item.path.name} — original",
            visible=visible,
        )
        viewer.add_labels(
            item.result.instance_mask,
            name=f"{item.path.name} — watershed instances",
            opacity=0.55,
            visible=visible,
        )
        viewer.add_image(
            item.annotated,
            name=f"{item.path.name} — detections",
            visible=visible,
        )
    napari.run()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-count blueberries with Algorithm 2, using only input "
            "images also present in the matching folder."
        )
    )
    parser.add_argument("--input", type=Path, default=Path("dataset_updated"))
    parser.add_argument("--match-folder", type=Path, default=Path("gt_images"))
    parser.add_argument("--output", type=Path, default=Path("results_ALG2"))
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.25,
        help="Cyan tint opacity for segmented blueberry pixels (0 to 1).",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Only save result images and CSV; do not open Napari.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    for folder in (args.input, args.match_folder):
        if not folder.is_dir():
            raise SystemExit(f"Folder does not exist: {folder}")
    if not 0.0 <= args.opacity <= 1.0:
        raise SystemExit("--opacity must be between 0 and 1")

    processed = process_images(
        args.input, args.match_folder, args.output, args.opacity
    )
    if not processed:
        raise SystemExit(
            f"No matching supported images found between {args.input} "
            f"and {args.match_folder}"
        )

    if not args.no_viewer:
        QApplication.instance() or QApplication([])
        show_results(processed)


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Elapsed time: {time.time() - start:.2f} seconds")
