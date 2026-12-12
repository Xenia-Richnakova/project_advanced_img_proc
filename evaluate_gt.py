"""Evaluate blueberry segmentation and detection against painted instance masks.

Computes:
  - IoU: Global binary IoU, Mean per-image IoU, and Mean matched-instance IoU.
  - mAP: Mask mAP@0.50, Mask mAP@0.75, and COCO-style Mask mAP@[0.50:0.95],
         plus instance Precision, Recall, and F1 at IoU >= 0.50.
  - Accuracy: Full-image pixel accuracy, Muffin-ROI pixel accuracy (excludes
              the white table), and Exact-count accuracy (+ Count MAE).

Examples
--------
Evaluate your current BlueberryDetector directly::

    python evaluate_gt.py --images gt_images --masks gt_masks --csv eval_results.csv

Evaluate a second algorithm from pre-saved integer PNG prediction masks::

    python evaluate_gt.py --images gt_images --masks gt_masks --pred-masks alg2_masks
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class InstanceInfo:
    """Compact representation of one labeled instance for fast exact mask IoU."""

    label_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area: int
    score: float = 1.0  # Confidence proxy used to rank detections for mAP


@dataclass
class ImageEvaluation:
    """Per-image metrics for reporting and CSV export."""

    image_name: str
    gt_count: int
    pred_count: int
    binary_iou: float
    pixel_accuracy: float
    roi_pixel_accuracy: float
    tp_50: int
    fp_50: int
    fn_50: int
    mean_matched_iou: float


def load_instance_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not read mask: {path}")
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.int32)


def extract_instances(
    instance_mask: np.ndarray,
    scores_by_id: Optional[Dict[int, float]] = None,
) -> List[InstanceInfo]:
    """Extract tight bounding boxes and pixel areas for every non-zero label ID."""
    instances: List[InstanceInfo] = []
    for label_id in np.unique(instance_mask):
        if label_id == 0:
            continue
        ys, xs = np.where(instance_mask == label_id)
        area = int(ys.size)
        if area == 0:
            continue
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        # Classical detectors lack neural softmax probabilities; area serves as
        # a transparent, detector-only ranking proxy when no score is supplied.
        score = float(scores_by_id.get(int(label_id), area)) if scores_by_id else float(area)
        instances.append(InstanceInfo(int(label_id), bbox, area, score))
    return instances


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def build_accepted_instance_mask(result) -> Tuple[np.ndarray, Dict[int, float]]:
    """Build a clean instance mask containing ONLY accepted detections.

    If DetectionResult already exposes `instance_mask`, use it directly.
    Otherwise, match each accepted detection in `result.detections` back to its
    connected component in `result.mask` so rejected shadows are excluded.
    """
    if hasattr(result, "instance_mask") and result.instance_mask is not None:
        inst_mask = result.instance_mask.astype(np.int32)
        scores = {
            idx: float(getattr(det, "confidence", det.area))
            for idx, det in enumerate(result.detections, start=1)
        }
        return inst_mask, scores

    binary = (result.mask > 0).astype(np.uint8)
    num_labels, cc_map, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    comp_boxes: Dict[int, Tuple[int, int, int, int]] = {}
    for comp_id in range(1, num_labels):
        x = int(stats[comp_id, cv2.CC_STAT_LEFT])
        y = int(stats[comp_id, cv2.CC_STAT_TOP])
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        comp_boxes[comp_id] = (x, y, x + w, y + h)

    accepted = np.zeros(binary.shape, dtype=np.int32)
    scores: Dict[int, float] = {}
    used_components: set[int] = set()

    for det_idx, det in enumerate(result.detections, start=1):
        dx, dy, dw, dh = det.bounding_box
        det_box = (dx, dy, dx + dw, dy + dh)

        best_comp = -1
        best_score = 0.0
        for comp_id, c_box in comp_boxes.items():
            if comp_id in used_components:
                continue
            ov = bbox_iou(det_box, c_box)
            if ov > best_score:
                best_score = ov
                best_comp = comp_id

        if best_comp != -1 and best_score > 0.1:
            used_components.add(best_comp)
            accepted[cc_map == best_comp] = det_idx
        else:
            # Fallback: crop raw binary mask inside the detection bounding box.
            h_img, w_img = binary.shape
            x1, y1 = max(0, dx), max(0, dy)
            x2, y2 = min(w_img, dx + dw), min(h_img, dy + dh)
            roi = binary[y1:y2, x1:x2] > 0
            accepted[y1:y2, x1:x2][roi] = det_idx

        scores[det_idx] = float(getattr(det, "confidence", det.area))

    return accepted, scores


def pairwise_mask_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    preds: List[InstanceInfo],
    gts: List[InstanceInfo],
) -> np.ndarray:
    """Compute exact (len(preds), len(gts)) pixel-level mask IoU matrix."""
    iou_matrix = np.zeros((len(preds), len(gts)), dtype=np.float64)
    for i, p in enumerate(preds):
        px1, py1, px2, py2 = p.bbox
        for j, g in enumerate(gts):
            gx1, gy1, gx2, gy2 = g.bbox
            ix1, iy1 = max(px1, gx1), max(py1, gy1)
            ix2, iy2 = min(px2, gx2), min(py2, gy2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            p_crop = pred_mask[iy1:iy2, ix1:ix2] == p.label_id
            g_crop = gt_mask[iy1:iy2, ix1:ix2] == g.label_id
            inter = int(np.count_nonzero(p_crop & g_crop))
            if inter == 0:
                continue
            union = p.area + g.area - inter
            iou_matrix[i, j] = inter / union if union > 0 else 0.0
    return iou_matrix


def match_at_threshold(
    iou_matrix: np.ndarray,
    preds: List[InstanceInfo],
    iou_threshold: float,
) -> Tuple[List[bool], List[float]]:
    """Greedy 1-to-1 matching in descending prediction score order."""
    n_preds, n_gts = iou_matrix.shape
    is_tp = [False] * n_preds
    matched_ious: List[float] = []
    if n_preds == 0 or n_gts == 0:
        return is_tp, matched_ious

    order = sorted(range(n_preds), key=lambda idx: preds[idx].score, reverse=True)
    matched_gts: set[int] = set()

    for p_idx in order:
        best_gt = -1
        best_iou = iou_threshold
        for g_idx in range(n_gts):
            if g_idx in matched_gts:
                continue
            val = float(iou_matrix[p_idx, g_idx])
            if val >= best_iou:
                best_iou = val
                best_gt = g_idx
        if best_gt != -1:
            matched_gts.add(best_gt)
            is_tp[p_idx] = True
            matched_ious.append(best_iou)

    return is_tp, matched_ious


def compute_ap_at_threshold(
    dataset_records: List[Tuple[str, List[InstanceInfo], int, np.ndarray]],
    iou_threshold: float,
) -> Tuple[float, float, float, float]:
    """Compute COCO 101-point interpolated AP, plus overall Precision, Recall, F1."""
    total_gt = sum(n_gts for _, _, n_gts, _ in dataset_records)
    scored_flags: List[Tuple[float, bool]] = []

    for _name, preds, _n_gts, iou_mat in dataset_records:
        tp_flags, _ = match_at_threshold(iou_mat, preds, iou_threshold)
        for pred, flag in zip(preds, tp_flags):
            scored_flags.append((pred.score, flag))

    if total_gt == 0:
        return (1.0, 1.0, 1.0, 1.0) if not scored_flags else (0.0, 0.0, 1.0, 0.0)
    if not scored_flags:
        return 0.0, 0.0, 0.0, 0.0

    scored_flags.sort(key=lambda item: item[0], reverse=True)
    tp_cum = np.cumsum([1.0 if flag else 0.0 for _, flag in scored_flags])
    fp_cum = np.cumsum([0.0 if flag else 1.0 for _, flag in scored_flags])

    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Monotonic precision envelope (right-to-left cumulative max).
    mpre = np.maximum.accumulate(precisions[::-1])[::-1]

    # COCO 101-point recall interpolation (0.00, 0.01, ..., 1.00).
    recall_levels = np.linspace(0.0, 1.0, 101)
    interp_prec = [
        float(mpre[recalls >= r][0]) if np.any(recalls >= r) else 0.0
        for r in recall_levels
    ]
    ap = float(np.mean(interp_prec))

    final_prec = float(precisions[-1])
    final_rec = float(recalls[-1])
    f1 = (
        2.0 * final_prec * final_rec / (final_prec + final_rec)
        if (final_prec + final_rec) > 0
        else 0.0
    )
    return ap, final_prec, final_rec, f1


def evaluate_dataset(
    images_dir: Path,
    gt_masks_dir: Path,
    pred_masks_dir: Optional[Path] = None,
) -> Tuple[List[ImageEvaluation], Dict[str, float]]:
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {images_dir}")

    detector = None
    if pred_masks_dir is None:
        from ALG1_blueberry_detector import BlueberryDetector

        detector = BlueberryDetector()

    per_image: List[ImageEvaluation] = []
    dataset_records: List[Tuple[str, List[InstanceInfo], int, np.ndarray]] = []

    global_inter = 0
    global_union = 0
    global_correct_px = 0
    global_total_px = 0
    global_roi_correct = 0
    global_roi_total = 0
    all_matched_ious: List[float] = []

    for img_path in image_paths:
        gt_path = gt_masks_dir / f"{img_path.stem}.png"
        if not gt_path.exists():
            print(f"[skip] No ground-truth mask found for {img_path.name}")
            continue

        gt_mask = load_instance_mask(gt_path)
        muffin_roi: Optional[np.ndarray] = None

        if pred_masks_dir is not None:
            pred_path = pred_masks_dir / f"{img_path.stem}.png"
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing prediction mask: {pred_path}")
            pred_mask = load_instance_mask(pred_path)
            scores_by_id = None
        else:
            result = detector.detect_file(img_path)
            pred_mask, scores_by_id = build_accepted_instance_mask(result)
            if hasattr(result, "muffin_mask") and result.muffin_mask is not None:
                muffin_roi = result.muffin_mask > 0

        if pred_mask.shape != gt_mask.shape:
            raise ValueError(
                f"Shape mismatch on {img_path.name}: pred={pred_mask.shape}, gt={gt_mask.shape}"
            )

        # 1. Binary segmentation metrics (IoU + Pixel Accuracy)
        gt_bin = gt_mask > 0
        pred_bin = pred_mask > 0
        inter = int(np.count_nonzero(gt_bin & pred_bin))
        union = int(np.count_nonzero(gt_bin | pred_bin))
        bin_iou = (inter / union) if union > 0 else 1.0

        correct_px = int(np.count_nonzero(gt_bin == pred_bin))
        total_px = int(gt_bin.size)
        pix_acc = correct_px / total_px

        # Muffin-ROI pixel accuracy (falls back to full image if ROI unavailable)
        if muffin_roi is not None and np.any(muffin_roi):
            roi_mask = muffin_roi | gt_bin
            roi_correct = int(np.count_nonzero((gt_bin == pred_bin) & roi_mask))
            roi_total = int(np.count_nonzero(roi_mask))
            roi_acc = roi_correct / roi_total
        else:
            roi_correct, roi_total, roi_acc = correct_px, total_px, pix_acc

        global_inter += inter
        global_union += union
        global_correct_px += correct_px
        global_total_px += total_px
        global_roi_correct += roi_correct
        global_roi_total += roi_total

        # 2. Instance-level matching
        gt_instances = extract_instances(gt_mask)
        pred_instances = extract_instances(pred_mask, scores_by_id)
        iou_mat = pairwise_mask_iou(pred_mask, gt_mask, pred_instances, gt_instances)

        tp_flags_50, matched_ious = match_at_threshold(iou_mat, pred_instances, 0.50)
        tp_50 = sum(tp_flags_50)
        fp_50 = len(pred_instances) - tp_50
        fn_50 = len(gt_instances) - tp_50
        mean_inst_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
        all_matched_ious.extend(matched_ious)

        dataset_records.append((img_path.name, pred_instances, len(gt_instances), iou_mat))
        per_image.append(
            ImageEvaluation(
                image_name=img_path.name,
                gt_count=len(gt_instances),
                pred_count=len(pred_instances),
                binary_iou=bin_iou,
                pixel_accuracy=pix_acc,
                roi_pixel_accuracy=roi_acc,
                tp_50=tp_50,
                fp_50=fp_50,
                fn_50=fn_50,
                mean_matched_iou=mean_inst_iou,
            )
        )

    if not per_image:
        raise SystemExit("No matching image/mask pairs were found.")

    # 3. COCO-style Mask mAP across IoU thresholds 0.50:0.05:0.95
    thresholds = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    ap_by_thresh: Dict[float, float] = {}
    prec_50 = rec_50 = f1_50 = 0.0
    for thresh in thresholds:
        ap, prec, rec, f1 = compute_ap_at_threshold(dataset_records, thresh)
        ap_by_thresh[thresh] = ap
        if thresh == 0.50:
            prec_50, rec_50, f1_50 = prec, rec, f1

    count_errors = [abs(r.pred_count - r.gt_count) for r in per_image]
    exact_matches = sum(1 for r in per_image if r.pred_count == r.gt_count)

    summary = {
        "images": float(len(per_image)),
        "global_binary_iou": (global_inter / global_union) if global_union > 0 else 1.0,
        "mean_image_iou": float(np.mean([r.binary_iou for r in per_image])),
        "mean_matched_instance_iou": float(np.mean(all_matched_ious)) if all_matched_ious else 0.0,
        "mAP_50": ap_by_thresh[0.50],
        "mAP_75": ap_by_thresh[0.75],
        "mAP_50_95": float(np.mean(list(ap_by_thresh.values()))),
        "precision_50": prec_50,
        "recall_50": rec_50,
        "f1_50": f1_50,
        "pixel_accuracy": global_correct_px / global_total_px,
        "roi_pixel_accuracy": global_roi_correct / global_roi_total,
        "exact_count_accuracy": exact_matches / len(per_image),
        "count_mae": float(np.mean(count_errors)),
    }
    return per_image, summary


def print_report(per_image: List[ImageEvaluation], summary: Dict[str, float]) -> None:
    header = (
        f"{'Image':<20} {'GT':>3} {'Pred':>4} {'IoU':>7} "
        f"{'PixAcc':>7} {'ROIAcc':>7} {'TP':>3} {'FP':>3} {'FN':>3}"
    )
    print(header)
    print("-" * len(header))
    for r in per_image:
        print(
            f"{r.image_name:<20} {r.gt_count:>3d} {r.pred_count:>4d} "
            f"{r.binary_iou:>7.3f} {r.pixel_accuracy:>7.3f} {r.roi_pixel_accuracy:>7.3f} "
            f"{r.tp_50:>3d} {r.fp_50:>3d} {r.fn_50:>3d}"
        )

    print("\n=== Dataset Summary ===")
    print(f"Evaluated images          : {int(summary['images'])}")
    print(f"Global Binary IoU         : {summary['global_binary_iou']:.4f}")
    print(f"Mean Per-Image IoU        : {summary['mean_image_iou']:.4f}")
    print(f"Mean Matched Instance IoU : {summary['mean_matched_instance_iou']:.4f}")
    print(f"Mask mAP@0.50             : {summary['mAP_50']:.4f}")
    print(f"Mask mAP@0.75             : {summary['mAP_75']:.4f}")
    print(f"Mask mAP@[0.50:0.95]      : {summary['mAP_50_95']:.4f}")
    print(
        f"Instance P / R / F1 (@.50): "
        f"{summary['precision_50']:.4f} / {summary['recall_50']:.4f} / {summary['f1_50']:.4f}"
    )
    print(f"Pixel Accuracy (full img) : {summary['pixel_accuracy']:.4f}")
    print(f"Pixel Accuracy (muffin)   : {summary['roi_pixel_accuracy']:.4f}")
    print(f"Exact-Count Accuracy      : {summary['exact_count_accuracy']:.4f}")
    print(f"Count MAE (berries/img)   : {summary['count_mae']:.4f}")


def save_csv(path: Path, per_image: List[ImageEvaluation]) -> None:
    fields = [
        "image_name",
        "gt_count",
        "pred_count",
        "binary_iou",
        "pixel_accuracy",
        "roi_pixel_accuracy",
        "tp_50",
        "fp_50",
        "fn_50",
        "mean_matched_iou",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in per_image:
            writer.writerow(row.__dict__)
    print(f"\nSaved per-image results to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate blueberry segmentation metrics.")
    parser.add_argument("--images", type=Path, required=True, help="Folder of test images")
    parser.add_argument("--masks", type=Path, required=True, help="Folder of painted GT PNG masks")
    parser.add_argument(
        "--pred-masks",
        type=Path,
        default=None,
        help="Optional folder of pre-computed predicted PNG instance masks",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    per_image, summary = evaluate_dataset(args.images, args.masks, args.pred_masks)
    print_report(per_image, summary)
    if args.csv:
        save_csv(args.csv, per_image)


if __name__ == "__main__":
    main()