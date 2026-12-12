"""Object-oriented blueberry detection on muffin photographs.

Pipeline:
1. Downscale to a fixed working resolution for scale-invariant morphology.
2. Segment the muffin in CIELAB via chromatic distance from the background
   (robust to cast shadows), then take the convex hull so rim berries stay inside.
3. Segment blueberries relative to the muffin's own median dough (L*, b*) values.
4. Close glossy highlights, fill internal holes, and open thin crust cracks.
5. Filter contours by area ratio (relative to muffin area) and circularity.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import napari
import numpy as np
from qtpy.QtWidgets import QApplication


Point = Tuple[int, int]
Box = Tuple[int, int, int, int]


@dataclass(frozen=True)
class BlueberryDetectorConfig:
    """Parameters that control CIELAB segmentation and candidate filtering."""

    work_max_dim: int = 1024

    # Muffin localization: minimum (a*, b*) distance from background border color.
    # Cast shadows have low chroma distance and are automatically excluded.
    muffin_chroma_min: float = 12.0
    muffin_kernel: int = 15

    # Blueberry segmentation relative to dough (65th percentile inside muffin):
    # Blueberries are both much darker (lower L) and less yellow/brown (lower b).
    # These thresholds are intentionally permissive: glossy highlights and
    # partially visible blueberries can be lighter and less blue than the
    # darkest berry pixels.
    min_l_drop: float = 30.0
    min_b_drop: float = 9.0
    max_berry_l: int = 110

    # Morphology at working resolution (work_max_dim).
    close_kernel: int = 7
    open_kernel: int = 7

    # Shape filtering (area expressed as a fraction of total muffin area).
    min_area_ratio: float = 0.006
    max_area_ratio: float = 0.30
    min_circularity: float = 0.14

    # Shadow rejection: crescent shape + matte surface texture
    min_solidity: float = 0.62
    max_aspect_ratio: float = 5.0
    min_texture: float = 1.8


@dataclass(frozen=True)
class BlueberryDetection:
    """One accepted blueberry candidate."""

    center: Point
    bounding_box: Box
    area: float
    circularity: float


@dataclass
class DetectionResult:
    """All outputs produced for one image (at original resolution)."""

    image: np.ndarray
    muffin_mask: np.ndarray
    raw_berry_mask: np.ndarray
    mask: np.ndarray
    detections: List[BlueberryDetection]

    @property
    def count(self) -> int:
        return len(self.detections)


class BlueberryDetector:
    """Detect blueberries using CIELAB dough-contrast and shape constraints."""

    def __init__(self, config: Optional[BlueberryDetectorConfig] = None) -> None:
        self.config = config or BlueberryDetectorConfig()
        for name in ("muffin_kernel", "close_kernel", "open_kernel"):
            value = getattr(self.config, name)
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be a positive odd number")

    def detect_file(self, image_path: Path) -> DetectionResult:
        """Read an image from disk and detect blueberries in it."""
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.detect_array(rgb_image)

    def detect_array(self, rgb_image: np.ndarray) -> DetectionResult:
        """Detect blueberries in an RGB uint8 image array."""
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape (height, width, 3)")
        if rgb_image.dtype != np.uint8:
            raise ValueError("Expected an 8-bit image (numpy.uint8)")

        orig_h, orig_w = rgb_image.shape[:2]
        scale = min(1.0, self.config.work_max_dim / max(orig_h, orig_w))
        if scale < 1.0:
            work_w = max(1, int(round(orig_w * scale)))
            work_h = max(1, int(round(orig_h * scale)))
            work_rgb = cv2.resize(rgb_image, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_rgb = rgb_image

        lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)
        muffin_mask_work = self._segment_muffin(lab)
        raw_mask_work, clean_mask_work = self._segment_blueberries(lab, muffin_mask_work)
        detections = self._find_detections(clean_mask_work, muffin_mask_work, lab, scale)

        # Map masks back to original resolution so they match ground-truth masks 1:1.
        if scale < 1.0:
            muffin_mask = cv2.resize(muffin_mask_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            raw_mask = cv2.resize(raw_mask_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            clean_mask = cv2.resize(clean_mask_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            muffin_mask, raw_mask, clean_mask = muffin_mask_work, raw_mask_work, clean_mask_work

        return DetectionResult(rgb_image, muffin_mask, raw_mask, clean_mask, detections)

    def _segment_muffin(self, lab: np.ndarray) -> np.ndarray:
        """Isolate the muffin via chromatic distance from the table, then enclosing circle."""
        cfg = self.config
        h, w = lab.shape[:2]
        lab_f = cv2.GaussianBlur(lab, (5, 5), 0).astype(np.float32)

        # Estimate background (a*, b*) from the outer 5% border of the photo.
        border = max(5, int(0.05 * min(h, w)))
        border_pixels = np.concatenate(
            [
                lab_f[:border, :, 1:3].reshape(-1, 2),
                lab_f[-border:, :, 1:3].reshape(-1, 2),
                lab_f[:, :border, 1:3].reshape(-1, 2),
                lab_f[:, -border:, 1:3].reshape(-1, 2),
            ],
            axis=0,
        )
        bg_ab = np.median(border_pixels, axis=0)

        chroma_dist = np.hypot(lab_f[:, :, 1] - bg_ab[0], lab_f[:, :, 2] - bg_ab[1])

        # Use muffin_chroma_min directly instead of Otsu so the shaded right slope isn't lost.
        dough_mask = (chroma_dist >= cfg.muffin_chroma_min).astype(np.uint8) * 255

        crumb_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.muffin_kernel, cfg.muffin_kernel)
        )
        dough_mask = cv2.morphologyEx(dough_mask, cv2.MORPH_OPEN, crumb_kernel)
        dough_mask = cv2.morphologyEx(dough_mask, cv2.MORPH_CLOSE, close_kernel)

        contours, _ = cv2.findContours(dough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        muffin_region = np.zeros_like(dough_mask)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            # Reconstruct the full circular silhouette across wide rim blueberries.
            (cx, cy), radius = cv2.minEnclosingCircle(largest)
            cv2.circle(
                muffin_region,
                (int(round(cx)), int(round(cy))),
                int(round(radius)),
                255,
                thickness=cv2.FILLED,
            )

        return muffin_region

    def _segment_blueberries(
        self, lab: np.ndarray, muffin_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Segment dark, cool-toned blueberries relative to the muffin dough."""
        cfg = self.config
        muffin_bool = muffin_mask > 0
        if not np.any(muffin_bool):
            empty = np.zeros_like(muffin_mask)
            return empty, empty

        l_chan = lab[:, :, 0].astype(np.float32)
        b_chan = lab[:, :, 2].astype(np.float32)

        # 65th percentile reliably targets lit/midtone golden dough even with big berries.
        dough_l = float(np.percentile(l_chan[muffin_bool], 65))
        dough_b = float(np.percentile(b_chan[muffin_bool], 65))

        is_dark = (dough_l - l_chan) >= cfg.min_l_drop
        is_not_bright = l_chan <= cfg.max_berry_l
        is_cool = (dough_b - b_chan) >= cfg.min_b_drop

        raw_mask = (muffin_bool & is_dark & is_not_bright & is_cool).astype(np.uint8) * 255

        # 1. Light close to bridge narrow specular glints near berry edges.
        close_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.close_kernel, cfg.close_kernel)
        )
        clean = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_k)

        # 2. Fill enclosed specular highlights inside each berry.
        clean = self._fill_holes(clean)

        # 3. Open to remove thin dark dough cracks and tiny crumbs.
        open_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.open_kernel, cfg.open_kernel)
        )
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, open_k)
        clean = cv2.bitwise_and(clean, muffin_mask)

        return raw_mask, clean

    @staticmethod
    def _fill_holes(binary_mask: np.ndarray) -> np.ndarray:
        """Fill internal holes (e.g., glossy highlights) in a binary mask."""
        filled = np.zeros_like(binary_mask)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled

    def _find_detections(
        self,
        mask: np.ndarray,
        muffin_mask: np.ndarray,
        lab: np.ndarray,
        scale: float,
    ) -> List[BlueberryDetection]:
        cfg = self.config
        muffin_area = float(np.count_nonzero(muffin_mask))
        if muffin_area == 0:
            return []

        min_area = muffin_area * cfg.min_area_ratio
        max_area = muffin_area * cfg.max_area_ratio

        # High-pass lightness map: ignores smooth shadow gradients, highlights berry skin texture.
        l_chan = lab[:, :, 0].astype(np.float32)
        high_freq = np.abs(l_chan - cv2.GaussianBlur(l_chan, (9, 9), 0))
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[BlueberryDetection] = []
        inv_scale = 1.0 / scale

        for i, contour in enumerate(contours):
            area_work = float(cv2.contourArea(contour))
            if not min_area <= area_work <= max_area:
                continue

            perimeter = float(cv2.arcLength(contour, closed=True))
            if perimeter == 0:
                continue
            circularity = 4.0 * np.pi * area_work / (perimeter * perimeter)

            # 1. Solidity (low for crescent / banana shapes)
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area_work / hull_area if hull_area > 0 else 0.0

            # 2. Rotation-invariant aspect ratio (high for thin banana shadows)
            _, (rw, rh), _ = cv2.minAreaRect(contour)
            aspect_ratio = max(rw, rh) / max(min(rw, rh), 1e-6)

            # 3. Interior high-frequency texture (low for smooth table shadows)
            x, y, w, h = cv2.boundingRect(contour)
            blob_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(blob_mask, [contour - [x, y]], -1, 255, thickness=cv2.FILLED)
            interior = cv2.erode(blob_mask, erode_k)
            # Fall back to full blob only if a very thin candidate vanishes under erosion.
            sample_mask = interior > 0 if np.count_nonzero(interior) >= 20 else blob_mask > 0
            texture = float(np.mean(high_freq[y : y + h, x : x + w][sample_mask]))

            if (
                circularity < cfg.min_circularity
                or solidity < cfg.min_solidity
                or aspect_ratio > cfg.max_aspect_ratio
                or texture < cfg.min_texture
            ):
                print(
                    f"  [skip #{i}] circ={circularity:.2f}, sol={solidity:.2f}, "
                    f"ar={aspect_ratio:.2f}, tex={texture:.2f}"
                )
                continue

            print(
                f"  [KEEP #{i}] circ={circularity:.2f}, sol={solidity:.2f}, "
                f"ar={aspect_ratio:.2f}, tex={texture:.2f}"
            )

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue

            cx = int(round((moments["m10"] / moments["m00"]) * inv_scale))
            cy = int(round((moments["m01"] / moments["m00"]) * inv_scale))
            box = (
                int(round(x * inv_scale)),
                int(round(y * inv_scale)),
                int(round(w * inv_scale)),
                int(round(h * inv_scale)),
            )
            area_orig = area_work * inv_scale * inv_scale
            detections.append(BlueberryDetection((cx, cy), box, area_orig, circularity))

        return sorted(detections, key=lambda d: (d.center[1], d.center[0]))

    @staticmethod
    def annotate(result: DetectionResult) -> np.ndarray:
        """Return an RGB copy with bounding boxes, centers and the count."""
        annotated = cv2.cvtColor(result.image.copy(), cv2.COLOR_RGB2BGR)
        thickness = max(2, min(annotated.shape[:2]) // 300)
        font_scale = max(0.7, min(annotated.shape[:2]) / 900.0)

        for number, detection in enumerate(result.detections, start=1):
            x, y, width, height = detection.bounding_box
            cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 220, 0), thickness)
            cv2.circle(annotated, detection.center, thickness * 2, (0, 0, 255), -1)
            cv2.putText(
                annotated,
                str(number),
                (x, max(30, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 100, 0),
                thickness,
                cv2.LINE_AA,
            )

        cv2.putText(
            annotated,
            f"Blueberries: {result.count}",
            (25, int(45 * font_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 1.2,
            (0, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


class GroundTruthEvaluator:
    """Evaluate blueberry counts against a CSV ground-truth file."""

    def __init__(self, detector: BlueberryDetector) -> None:
        self.detector = detector

    def evaluate(self, folder: Path, ground_truth: Dict[str, int]) -> Dict[str, float]:
        errors: List[float] = []
        exact_matches = 0
        for relative_name, expected_count in ground_truth.items():
            result = self.detector.detect_file(folder / relative_name)
            error = abs(result.count - expected_count)
            errors.append(float(error))
            exact_matches += int(error == 0)

        if not errors:
            raise ValueError("Ground-truth CSV contains no images")
        return {
            "images": float(len(errors)),
            "mean_absolute_error": float(np.mean(errors)),
            "exact_count_accuracy": exact_matches / len(errors),
        }


class NapariDemo:
    """Display original, muffin ROI, raw/cleaned masks, and detections in Napari."""

    def __init__(self, result: DetectionResult) -> None:
        self.result = result

    def show(self) -> None:
        viewer = napari.Viewer(title=f"Blueberry detector — {self.result.count} found")
        viewer.add_image(self.result.image, name="Original")
        viewer.add_image(self.result.muffin_mask, name="1. Muffin ROI", colormap="yellow", opacity=0.25, visible=False)
        viewer.add_image(self.result.raw_berry_mask, name="2. Raw berry mask", colormap="magenta", opacity=0.45, visible=False)
        viewer.add_image(self.result.mask, name="3. Cleaned berry mask", colormap="cyan", opacity=0.55)
        viewer.add_image(BlueberryDetector.annotate(self.result), name="4. Detections")
        napari.run()


def load_ground_truth(csv_path: Path) -> Dict[str, int]:
    """Load a CSV containing ``image,count`` columns."""
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"image", "count"}.issubset(reader.fieldnames):
            raise ValueError("Ground-truth CSV must contain image,count columns")
        return {row["image"]: int(row["count"]) for row in reader}


def build_argument_parser() -> argparse.ArgumentParser:
    defaults = BlueberryDetectorConfig()
    parser = argparse.ArgumentParser(description="Count blueberries on muffin images.")
    parser.add_argument("--image", type=Path, help="Image to detect and display in Napari")
    parser.add_argument("--folder", type=Path, help="Folder containing evaluation images")
    parser.add_argument("--ground-truth", type=Path, help="CSV with image,count columns")
    parser.add_argument("--muffin-chroma-min", type=float, default=defaults.muffin_chroma_min)
    parser.add_argument("--min-l-drop", type=float, default=defaults.min_l_drop)
    parser.add_argument("--min-b-drop", type=float, default=defaults.min_b_drop)
    parser.add_argument("--max-berry-l", type=int, default=defaults.max_berry_l)
    parser.add_argument("--close-kernel", type=int, default=defaults.close_kernel)
    parser.add_argument("--open-kernel", type=int, default=defaults.open_kernel)
    parser.add_argument("--min-area-ratio", type=float, default=defaults.min_area_ratio)
    parser.add_argument("--max-area-ratio", type=float, default=defaults.max_area_ratio)
    parser.add_argument("--min-circularity", type=float, default=defaults.min_circularity)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    config = BlueberryDetectorConfig(
        muffin_chroma_min=args.muffin_chroma_min,
        min_l_drop=args.min_l_drop,
        min_b_drop=args.min_b_drop,
        max_berry_l=args.max_berry_l,
        close_kernel=args.close_kernel,
        open_kernel=args.open_kernel,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        min_circularity=args.min_circularity,
    )
    detector = BlueberryDetector(config)

    if args.ground_truth:
        if not args.folder:
            raise SystemExit("--ground-truth requires --folder")
        metrics = GroundTruthEvaluator(detector).evaluate(args.folder, load_ground_truth(args.ground_truth))
        print(f"Images: {int(metrics['images'])}")
        print(f"Mean absolute count error: {metrics['mean_absolute_error']:.3f}")
        print(f"Exact-count accuracy: {metrics['exact_count_accuracy']:.3f}")
        return

    if not args.image:
        raise SystemExit("Provide --image or --ground-truth with --folder")
    result = detector.detect_file(args.image)
    print(f"{args.image}: {result.count} blueberries detected")
    app = QApplication.instance() or QApplication([])
    NapariDemo(result).show()


if __name__ == "__main__":
    main()
