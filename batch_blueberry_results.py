"""Batch-count blueberries and create segmentation results.

Run from the project directory::

    python batch_blueberry_results.py

The script reads images from ``dataset_updated``, uses ``BlueberryDetector``
from ``blueberry_detector.py``, writes annotated segmentation images to
``results``, and creates ``results/blueberry_counts.csv``.  A Napari viewer is
opened after processing so the original image, cleaned segmentation mask, and
detections can be inspected with mask opacity set to 0.25.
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

from ALG1_blueberry_detector import BlueberryDetector, DetectionResult


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass
class ProcessedImage:
    """One processed image and its detector output."""

    path: Path
    result: DetectionResult
    annotated: np.ndarray


def make_segmentation_overlay(
    result: DetectionResult, opacity: float = 0.25
) -> np.ndarray:
    """Draw the detector's boxes and tint segmented blueberries cyan."""
    annotated = BlueberryDetector.annotate(result)
    color_layer = np.zeros_like(annotated)
    color_layer[:, :, 1] = 255
    color_layer[:, :, 2] = 255
    blended = cv2.addWeighted(annotated, 1.0 - opacity, color_layer, opacity, 0)
    segmented = result.mask > 0
    output = annotated.copy()
    output[segmented] = blended[segmented]
    return output


def image_paths(folder: Path) -> List[Path]:
    """Return supported image files in deterministic order."""
    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )


def process_images(
    input_folder: Path, output_folder: Path, opacity: float
) -> List[ProcessedImage]:
    """Run the detector, save overlays, and return results for Napari."""
    output_folder.mkdir(parents=True, exist_ok=True)
    processed: List[ProcessedImage] = []
    csv_path = output_folder / "blueberry_counts.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image", "detected_count"])

        for path in image_paths(input_folder):
            result = BlueberryDetector().detect_file(path)
            annotated = make_segmentation_overlay(result, opacity)
            output_path = output_folder / path.name
            success = cv2.imwrite(
                str(output_path),
                cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if not success:
                raise OSError(f"Could not save result image: {output_path}")
            writer.writerow([path.name, result.count])
            processed.append(ProcessedImage(path, result, annotated))
            print(f"{path.name}: {result.count} blueberries -> {output_path}")

    print(f"CSV written to {csv_path}")
    return processed


def show_results(processed: List[ProcessedImage], opacity: float) -> None:
    """Open all processed images in Napari with the cleaned masks visible."""
    if not processed:
        return

    viewer = napari.Viewer(title="Blueberry batch results")
    for index, item in enumerate(processed):
        visible = index == 0
        viewer.add_image(
            item.result.image,
            name=f"{item.path.name} — original",
            visible=visible,
        )
        viewer.add_image(
            item.result.mask,
            name=f"{item.path.name} — segmented blueberries",
            colormap="cyan",
            opacity=opacity,
            visible=visible,
        )
        viewer.add_image(
            item.annotated,
            name=f"{item.path.name} — detections",
            visible=visible,
        )
    napari.run()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch-count blueberries in dataset_updated.")
    parser.add_argument("--input", type=Path, default=Path("dataset_updated"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--opacity", type=float, default=0.25)
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Only save result images and CSV; do not open Napari.",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if not args.input.is_dir():
        raise SystemExit(f"Input folder does not exist: {args.input}")
    if not 0.0 <= args.opacity <= 1.0:
        raise SystemExit("--opacity must be between 0 and 1")

    processed = process_images(args.input, args.output, args.opacity)
    if not processed:
        raise SystemExit(f"No supported images found in {args.input}")
    if not args.no_viewer:
        QApplication.instance() or QApplication([])
        show_results(processed, args.opacity)


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"Elapsed time: {time.time() - start:.2f} seconds")