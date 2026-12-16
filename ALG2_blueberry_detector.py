"""Algorithm 2: SLIC Superpixels + CIELAB K-Means + Distance-Transform Watershed.

Pipeline:
1. Locate the muffin region via background chromatic distance and crop tightly
   so all SLIC superpixels concentrate on the muffin.
2. Over-segment into edge-adhering SLIC superpixels and drop smooth tabletop /
   cast-shadow superpixels using median high-pass texture BEFORE clustering.
3. Run deterministic K-Means clustering (K=3) in weighted CIELAB space on the
   remaining superpixels to separate lit dough, shaded dough, and blueberries.
4. Separate touching blueberries with Euclidean distance transform + marker-
   controlled Watershed.
5. Filter candidate instances and export 1:1 aligned integer instance masks.

Examples
--------
Inspect one image and all intermediate stages in Napari::

    python ALG2_blueberry_detector.py --image gt_images/38_5.jpg --verbose

Generate integer PNG instance masks for all images (for evaluate_gt.py)::

    python ALG2_blueberry_detector.py --folder gt_images --save-masks alg2_masks
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import napari
import numpy as np
from qtpy.QtWidgets import QApplication
from skimage.segmentation import mark_boundaries, slic


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
Point = Tuple[int, int]
Box = Tuple[int, int, int, int]


@dataclass(frozen=True)
class SlicKMeansConfig:
    """Parameters for SLIC + K-Means + Watershed blueberry segmentation."""

    work_max_dim: int = 1024
    muffin_chroma_min: float = 10.0
    muffin_kernel: int = 15

    # 1. SLIC superpixel over-segmentation
    n_segments: int = 450
    compactness: float = 10.0
    min_sp_texture: float = 2.0

    # 2. Unsupervised CIELAB K-Means clustering
    k_clusters: int = 3
    weight_a: float = 0.5
    weight_b: float = 2.1
    # Restored near Params 1 so brighter muffins (122_4, 123_4) are never zeroed out
    max_cluster_l: float = 64.0
    min_cluster_l_gap: float = 22.0
    min_cluster_b_gap: float = 6.5

    # 3. Light morphological cleanup before watershed
    close_kernel: int = 5
    open_kernel: int = 5

    # 4. Marker-controlled distance-transform watershed (splits 38_5 / 49_5 without over-splitting)
    watershed_min_dist_ratio: float = 0.23
    watershed_peak_rel: float = 0.58
    watershed_min_area_ratio: float = 0.06

    # 5. Final instance filtering
    min_area_ratio: float = 0.010
    max_area_ratio: float = 0.35
    min_inst_texture: float = 2.8
    max_core_l: float = 60.0


@dataclass(frozen=True)
class BlueberryDetection:
    """One accepted blueberry instance."""

    center: Point
    bounding_box: Box
    area: float
    texture: float
    core_l: float
    confidence: float


@dataclass
class SlicDetectionResult:
    """Full outputs including visualizable SLIC and K-Means layers for Napari."""

    image: np.ndarray
    muffin_mask: np.ndarray
    slic_overlay: np.ndarray
    kmeans_map: np.ndarray
    mask: np.ndarray
    instance_mask: np.ndarray
    detections: List[BlueberryDetection]

    @property
    def count(self) -> int:
        return len(self.detections)


class SlicKMeansBlueberryDetector:
    """Detect and separate blueberries via SLIC + CIELAB K-Means + Watershed."""

    def __init__(
        self,
        config: Optional[SlicKMeansConfig] = None,
        verbose: bool = False,
    ) -> None:
        self.config = config or SlicKMeansConfig()
        self.verbose = verbose
        for name in ("muffin_kernel", "close_kernel", "open_kernel"):
            val = getattr(self.config, name)
            if val < 1 or val % 2 == 0:
                raise ValueError(f"{name} must be a positive odd number")

    def detect_file(self, image_path: Path) -> SlicDetectionResult:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.detect_array(rgb)

    def detect_array(self, rgb_image: np.ndarray) -> SlicDetectionResult:
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError("Expected an RGB uint8 image with shape (H, W, 3)")
        if rgb_image.dtype != np.uint8:
            raise ValueError("Expected numpy.uint8 RGB image")

        cfg = self.config
        orig_h, orig_w = rgb_image.shape[:2]
        scale = min(1.0, cfg.work_max_dim / max(orig_h, orig_w))
        if scale < 1.0:
            work_w = max(1, int(round(orig_w * scale)))
            work_h = max(1, int(round(orig_h * scale)))
            work_rgb = cv2.resize(rgb_image, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_rgb = rgb_image

        work_h, work_w = work_rgb.shape[:2]
        lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        # 1. Locate muffin ROI and tight crop around it
        muffin_roi_work, bg_ab, (mcx, mcy), mrad = self._locate_muffin(lab)
        if mrad <= 0:
            empty_u8 = np.zeros((orig_h, orig_w), dtype=np.uint8)
            empty_i32 = np.zeros((orig_h, orig_w), dtype=np.int32)
            return SlicDetectionResult(
                rgb_image, empty_u8, rgb_image.copy(), empty_u8, empty_u8, empty_i32, []
            )

        pad = int(round(mrad * 0.12))
        x1 = max(0, int(round(mcx - mrad)) - pad)
        y1 = max(0, int(round(mcy - mrad)) - pad)
        x2 = min(work_w, int(round(mcx + mrad)) + pad)
        y2 = min(work_h, int(round(mcy + mrad)) + pad)

        crop_rgb = work_rgb[y1:y2, x1:x2]
        crop_lab = lab[y1:y2, x1:x2]
        crop_roi = muffin_roi_work[y1:y2, x1:x2] > 0

        # High-pass lightness map: tabletop shadows are smooth (~0.7–1.4), berries are textured (~3–10)
        l_crop = crop_lab[:, :, 0]
        high_freq = np.abs(l_crop - cv2.GaussianBlur(l_crop, (9, 9), 0))

        # 2. SLIC superpixels + 3. Unsupervised CIELAB K-Means clustering
        sp_labels, crop_kmeans, crop_berry_mask = self._cluster_superpixels(
            crop_rgb, crop_lab, crop_roi, high_freq, bg_ab
        )

        # 4. Marker-controlled distance-transform watershed
        muffin_area = float(np.count_nonzero(crop_roi))
        split_crop = self._watershed_split(crop_berry_mask, muffin_area, mrad)

        # 5. Filter candidate instances and assemble full-resolution outputs
        inv_scale = 1.0 / scale
        detections, inst_crop = self._filter_instances(
            split_crop, l_crop, high_freq, muffin_area, x1, y1, inv_scale
        )

        # Embed crop outputs back into working resolution
        slic_vis_work = work_rgb.copy()
        slic_crop_vis = (mark_boundaries(crop_rgb, sp_labels, color=(1, 1, 0)) * 255).astype(np.uint8)
        slic_vis_work[y1:y2, x1:x2] = slic_crop_vis

        kmeans_work = np.zeros((work_h, work_w), dtype=np.uint8)
        kmeans_work[y1:y2, x1:x2] = crop_kmeans

        berry_work = np.zeros((work_h, work_w), dtype=np.uint8)
        berry_work[y1:y2, x1:x2] = crop_berry_mask

        inst_work = np.zeros((work_h, work_w), dtype=np.int32)
        inst_work[y1:y2, x1:x2] = inst_crop

        if scale < 1.0:
            muffin_mask = cv2.resize(muffin_roi_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            slic_overlay = cv2.resize(slic_vis_work, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            kmeans_map = cv2.resize(kmeans_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            clean_mask = cv2.resize(berry_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            inst_mask = cv2.resize(
                inst_work.astype(np.uint16), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ).astype(np.int32)
        else:
            muffin_mask = muffin_roi_work
            slic_overlay = slic_vis_work
            kmeans_map = kmeans_work
            clean_mask = berry_work
            inst_mask = inst_work

        return SlicDetectionResult(
            rgb_image,
            muffin_mask,
            slic_overlay,
            kmeans_map,
            clean_mask,
            inst_mask,
            detections,
        )

    def _locate_muffin(
        self, lab: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], float]:
        cfg = self.config
        h, w = lab.shape[:2]
        lab_blur = cv2.GaussianBlur(lab, (5, 5), 0)

        border = max(5, int(0.05 * min(h, w)))
        border_ab = np.concatenate(
            [
                lab_blur[:border, :, 1:3].reshape(-1, 2),
                lab_blur[-border:, :, 1:3].reshape(-1, 2),
                lab_blur[:, :border, 1:3].reshape(-1, 2),
                lab_blur[:, -border:, 1:3].reshape(-1, 2),
            ],
            axis=0,
        )
        bg_ab = np.median(border_ab, axis=0)
        chroma_dist = np.hypot(lab_blur[:, :, 1] - bg_ab[0], lab_blur[:, :, 2] - bg_ab[1])

        dough_mask = (chroma_dist >= cfg.muffin_chroma_min).astype(np.uint8) * 255
        crumb_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        close_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.muffin_kernel, cfg.muffin_kernel)
        )
        dough_mask = cv2.morphologyEx(dough_mask, cv2.MORPH_OPEN, crumb_k)
        dough_mask = cv2.morphologyEx(dough_mask, cv2.MORPH_CLOSE, close_k)

        contours, _ = cv2.findContours(dough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        muffin_roi = np.zeros((h, w), dtype=np.uint8)
        if not contours:
            return muffin_roi, bg_ab, (0.0, 0.0), 0.0

        largest = max(contours, key=cv2.contourArea)
        largest_area = cv2.contourArea(largest)
        (lx, ly), lrad = cv2.minEnclosingCircle(largest)

        # Keep nearby dough lobes if a large blueberry splits the dough mask
        kept = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 0.10 * largest_area:
                continue
            (cx, cy), _ = cv2.minEnclosingCircle(cnt)
            if np.hypot(cx - lx, cy - ly) <= max(lrad * 1.8, 120.0):
                kept.append(cnt)

        merged_pts = np.vstack(kept)
        (mcx, mcy), mrad = cv2.minEnclosingCircle(merged_pts)
        cv2.circle(
            muffin_roi,
            (int(round(mcx)), int(round(mcy))),
            int(round(mrad * 1.02)),
            255,
            thickness=cv2.FILLED,
        )
        return muffin_roi, bg_ab, (float(mcx), float(mcy)), float(mrad)

    def _cluster_superpixels(
        self,
        crop_rgb: np.ndarray,
        crop_lab: np.ndarray,
        crop_roi: np.ndarray,
        high_freq: np.ndarray,
        bg_ab: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        sp_labels = slic(
            crop_rgb,
            n_segments=cfg.n_segments,
            compactness=cfg.compactness,
            start_label=1,
            channel_axis=-1,
        )

        valid_ids: List[int] = []
        feats: List[List[float]] = []

        for sid in np.unique(sp_labels):
            m = sp_labels == sid
            if float(np.mean(crop_roi[m])) < 0.5:
                continue

            ml = float(np.mean(crop_lab[:, :, 0][m]))
            ma = float(np.mean(crop_lab[:, :, 1][m]))
            mb = float(np.mean(crop_lab[:, :, 2][m]))
            med_tex = float(np.median(high_freq[m]))
            sp_chroma = float(np.hypot(ma - bg_ab[0], mb - bg_ab[1]))

            # Exclude smooth tabletop & smooth cast-shadow superpixels BEFORE clustering
            if med_tex < cfg.min_sp_texture:
                continue
            if ml > 145.0 and sp_chroma < 10.0:
                continue

            valid_ids.append(int(sid))
            feats.append([ml, ma * cfg.weight_a, mb * cfg.weight_b])

        kmeans_map = np.zeros(crop_roi.shape, dtype=np.uint8)
        berry_mask = np.zeros(crop_roi.shape, dtype=np.uint8)

        if len(valid_ids) < cfg.k_clusters:
            return sp_labels, kmeans_map, berry_mask

        # Deterministic K-Means++ in weighted CIELAB superpixel space
        cv2.setRNGSeed(42)
        feats_arr = np.array(feats, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
        _, labels_km, centers = cv2.kmeans(
            feats_arr, cfg.k_clusters, None, criteria, 10, cv2.KMEANS_PP_CENTERS
        )
        labels_km = labels_km.ravel()

        center_l = centers[:, 0]
        center_b = centers[:, 2] / max(cfg.weight_b, 1e-6)

        # Rank clusters from darkest/coolest (berry) to lightest/warmest (lit dough)
        cluster_scores = center_l + 2.0 * center_b
        berry_cluster = int(np.argmin(cluster_scores))
        dough_cluster = int(np.argmax(center_l + 1.5 * center_b))

        l_gap = float(center_l[dough_cluster] - center_l[berry_cluster])
        b_gap = float(center_b[dough_cluster] - center_b[berry_cluster])

        if self.verbose:
            print(
                f"  [K-Means] berry_L={center_l[berry_cluster]:.1f}, "
                f"dough_L={center_l[dough_cluster]:.1f} (dL={l_gap:.1f}, db={b_gap:.1f})"
            )

        # Paint cluster map (1..K) for Napari inspection
        order = np.argsort(cluster_scores)  # 0 = darkest/coolest, K-1 = brightest/warmest
        rank_of = {int(c): r + 1 for r, c in enumerate(order)}
        for sid, cid in zip(valid_ids, labels_km):
            kmeans_map[sp_labels == sid] = rank_of[int(cid)]

        # Only accept the berry cluster if it is genuinely dark and separated from dough
        if (
            center_l[berry_cluster] <= cfg.max_cluster_l
            and l_gap >= cfg.min_cluster_l_gap
            and b_gap >= cfg.min_cluster_b_gap
        ):
            for sid, cid in zip(valid_ids, labels_km):
                if int(cid) == berry_cluster:
                    berry_mask[sp_labels == sid] = 255

        # Gentle close + fill glossy highlight holes + gentle open
        close_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.close_kernel, cfg.close_kernel)
        )
        open_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.open_kernel, cfg.open_kernel)
        )
        berry_mask = cv2.morphologyEx(berry_mask, cv2.MORPH_CLOSE, close_k)
        filled = np.zeros_like(berry_mask)
        fc, _ = cv2.findContours(berry_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, fc, -1, 255, thickness=cv2.FILLED)
        berry_mask = cv2.morphologyEx(filled, cv2.MORPH_OPEN, open_k)

        return sp_labels, kmeans_map, berry_mask

    def _watershed_split(
        self,
        binary_mask: np.ndarray,
        muffin_area: float,
        muffin_radius: float,
    ) -> np.ndarray:
        """Split touching blueberries via Euclidean distance transform + marker watershed."""
        cfg = self.config
        if np.count_nonzero(binary_mask) == 0 or muffin_area == 0:
            return np.zeros(binary_mask.shape, dtype=np.int32)

        n_cc, cc_map = cv2.connectedComponents((binary_mask > 0).astype(np.uint8), connectivity=8)
        out_labels = np.zeros(binary_mask.shape, dtype=np.int32)
        next_id = 1

        min_peak_dist = (
            max(10, int(round(muffin_radius * cfg.watershed_min_dist_ratio)))
            if cfg.watershed_min_dist_ratio > 0 and muffin_radius > 0
            else 0
        )
        peak_k = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (min_peak_dist * 2 + 1, min_peak_dist * 2 + 1)
            )
            if min_peak_dist > 0
            else None
        )

        for cc_id in range(1, n_cc):
            comp = (cc_map == cc_id).astype(np.uint8)
            comp_area = float(np.count_nonzero(comp))
            if comp_area / muffin_area < cfg.min_area_ratio:
                continue

            if peak_k is None or (comp_area / muffin_area) < cfg.watershed_min_area_ratio:
                out_labels[comp > 0] = next_id
                next_id += 1
                continue

            dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            dist_s = cv2.GaussianBlur(dist, (9, 9), 0)
            max_d = float(dist_s.max())
            if max_d < 8.0:
                out_labels[comp > 0] = next_id
                next_id += 1
                continue

            local_max = (dist_s == cv2.dilate(dist_s, peak_k)) & (
                dist_s >= max(8.0, cfg.watershed_peak_rel * max_d)
            )
            n_peaks, peak_lbl = cv2.connectedComponents(local_max.astype(np.uint8))

            if n_peaks <= 2:
                out_labels[comp > 0] = next_id
                next_id += 1
                continue

            markers = np.zeros(comp.shape, dtype=np.int32)
            markers[comp == 0] = 1
            markers[peak_lbl > 0] = peak_lbl[peak_lbl > 0] + 1

            inv_d = np.clip(255.0 * (1.0 - dist_s / max(max_d, 1e-6)), 0, 255).astype(np.uint8)
            cv2.watershed(cv2.cvtColor(inv_d, cv2.COLOR_GRAY2BGR), markers)

            for pid in range(2, n_peaks + 1):
                reg = (markers == pid) & (comp > 0)
                if np.any(reg):
                    out_labels[reg] = next_id
                    next_id += 1

        return out_labels

    def _filter_instances(
        self,
        label_map: np.ndarray,
        l_crop: np.ndarray,
        high_freq: np.ndarray,
        muffin_area: float,
        offset_x: int,
        offset_y: int,
        inv_scale: float,
    ) -> Tuple[List[BlueberryDetection], np.ndarray]:
        cfg = self.config
        candidates: List[Tuple[BlueberryDetection, int]] = []

        for iid in range(1, int(label_map.max()) + 1):
            reg = label_map == iid
            area_work = float(np.count_nonzero(reg))
            if area_work == 0:
                continue

            area_ratio = area_work / muffin_area
            if not cfg.min_area_ratio <= area_ratio <= cfg.max_area_ratio:
                if self.verbose:
                    print(f"  [skip #{iid}] area_ratio={area_ratio:.4f}")
                continue

            med_tex = float(np.median(high_freq[reg]))
            core_l = float(np.percentile(l_crop[reg], 25))
            if med_tex < cfg.min_inst_texture or core_l > cfg.max_core_l:
                if self.verbose:
                    print(f"  [skip #{iid}] area_r={area_ratio:.4f}, tex={med_tex:.2f}, core_l={core_l:.1f}")
                continue

            if self.verbose:
                print(f"  [KEEP #{iid}] area_r={area_ratio:.4f}, tex={med_tex:.2f}, core_l={core_l:.1f}")

            ys, xs = np.where(reg)
            x, y = int(xs.min()), int(ys.min())
            w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1

            cx = int(round((float(np.mean(xs)) + offset_x) * inv_scale))
            cy = int(round((float(np.mean(ys)) + offset_y) * inv_scale))
            box = (
                int(round((x + offset_x) * inv_scale)),
                int(round((y + offset_y) * inv_scale)),
                int(round(w * inv_scale)),
                int(round(h * inv_scale)),
            )
            area_orig = area_work * inv_scale * inv_scale
            confidence = max(1.0, 120.0 - core_l) * float(np.sqrt(area_work))
            det = BlueberryDetection((cx, cy), box, area_orig, med_tex, core_l, confidence)
            candidates.append((det, iid))

        candidates.sort(key=lambda item: (item[0].center[1], item[0].center[0]))
        detections: List[BlueberryDetection] = []
        accepted_inst = np.zeros(label_map.shape, dtype=np.int32)
        for new_id, (det, old_id) in enumerate(candidates, start=1):
            detections.append(det)
            accepted_inst[label_map == old_id] = new_id

        return detections, accepted_inst

    @staticmethod
    def annotate(result: SlicDetectionResult) -> np.ndarray:
        annotated = cv2.cvtColor(result.image.copy(), cv2.COLOR_RGB2BGR)
        thickness = max(2, min(annotated.shape[:2]) // 300)
        font_scale = max(0.7, min(annotated.shape[:2]) / 900.0)

        for number, det in enumerate(result.detections, start=1):
            x, y, w, h = det.bounding_box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 220, 0), thickness)
            cv2.circle(annotated, det.center, thickness * 2, (0, 0, 255), -1)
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
            f"Blueberries (Alg 2): {result.count}",
            (25, int(45 * font_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 1.2,
            (0, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


def show_napari(result: SlicDetectionResult) -> None:
    viewer = napari.Viewer(title=f"Alg 2 (SLIC + K-Means + Watershed) — {result.count} found")
    viewer.add_image(result.image, name="Original")
    viewer.add_image(result.muffin_mask, name="1. Muffin ROI", colormap="yellow", opacity=0.2, visible=False)
    viewer.add_image(result.slic_overlay, name="2. SLIC Superpixels", visible=False)
    viewer.add_labels(result.kmeans_map, name="3. K-Means Clusters (1=Berry)", opacity=0.45, visible=False)
    viewer.add_labels(result.instance_mask, name="4. Watershed Instances", opacity=0.55)
    viewer.add_image(SlicKMeansBlueberryDetector.annotate(result), name="5. Detections")
    napari.run()


def build_argument_parser() -> argparse.ArgumentParser:
    d = SlicKMeansConfig()
    parser = argparse.ArgumentParser(description="Alg 2: SLIC + K-Means + Watershed blueberry detector.")
    parser.add_argument("--image", type=Path, help="Single image to inspect in Napari")
    parser.add_argument("--folder", type=Path, help="Folder of images for batch mask export")
    parser.add_argument("--save-masks", type=Path, help="Output folder for predicted PNG instance masks")
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--n-segments", type=int, default=d.n_segments)
    parser.add_argument("--compactness", type=float, default=d.compactness)
    parser.add_argument("--min-sp-texture", type=float, default=d.min_sp_texture)
    parser.add_argument("--k-clusters", type=int, default=d.k_clusters)
    parser.add_argument("--watershed-min-dist-ratio", type=float, default=d.watershed_min_dist_ratio)
    parser.add_argument("--watershed-peak-rel", type=float, default=d.watershed_peak_rel)
    parser.add_argument("--min-area-ratio", type=float, default=d.min_area_ratio)
    parser.add_argument("--min-inst-texture", type=float, default=d.min_inst_texture)
    parser.add_argument("--max-core-l", type=float, default=d.max_core_l)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    cfg = SlicKMeansConfig(
        n_segments=args.n_segments,
        compactness=args.compactness,
        min_sp_texture=args.min_sp_texture,
        k_clusters=args.k_clusters,
        watershed_min_dist_ratio=args.watershed_min_dist_ratio,
        watershed_peak_rel=args.watershed_peak_rel,
        min_area_ratio=args.min_area_ratio,
        min_inst_texture=args.min_inst_texture,
        max_core_l=args.max_core_l,
    )
    detector = SlicKMeansBlueberryDetector(cfg, verbose=args.verbose)

    if args.folder and args.save_masks:
        args.save_masks.mkdir(parents=True, exist_ok=True)
        image_paths = sorted(
            p for p in args.folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for img_path in image_paths:
            res = detector.detect_file(img_path)
            out_path = args.save_masks / f"{img_path.stem}.png"
            cv2.imwrite(str(out_path), res.instance_mask.astype(np.uint8))
            print(f"{img_path.name}: {res.count} blueberries -> {out_path.name}")
        return

    if not args.image:
        raise SystemExit("Provide --image, or --folder with --save-masks")

    result = detector.detect_file(args.image)
    print(f"{args.image}: {result.count} blueberries detected")
    app = QApplication.instance() or QApplication([])
    show_napari(result)


if __name__ == "__main__":
    main()