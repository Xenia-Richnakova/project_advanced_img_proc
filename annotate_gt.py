"""Manual instance-mask annotator for blueberry ground truth in Napari.

Controls:
  2            : Paint brush
  3            : Fill bucket (great after outlining a berry)
  1            : Eraser
  m            : Switch to next unused blueberry ID (1, 2, 3, ...)
  [ / ]        : Smaller / larger brush
  Cmd+Z        : Undo stroke
  Shift+S      : Save current mask
  Shift+Right  : Save & open next image
  Shift+Left   : Save & open previous image

Example:
  python annotate_gt.py --images dataset_subset --masks gt_masks
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import napari
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_or_create_mask(mask_path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is not None and mask.shape == shape_hw:
            return mask.astype(np.uint8)
    return np.zeros(shape_hw, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paint blueberry instance masks in Napari.")
    parser.add_argument("--images", type=Path, required=True, help="Folder of muffin photos")
    parser.add_argument("--masks", type=Path, required=True, help="Output folder for PNG masks")
    args = parser.parse_args()

    image_paths = sorted(
        p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.images}")

    args.masks.mkdir(parents=True, exist_ok=True)
    state = {"idx": 0}

    first_rgb = load_rgb(image_paths[0])
    first_mask_path = args.masks / f"{image_paths[0].stem}.png"
    first_mask = load_or_create_mask(first_mask_path, first_rgb.shape[:2])

    viewer = napari.Viewer()
    img_layer = viewer.add_image(first_rgb, name="Muffin")
    labels_layer = viewer.add_labels(first_mask, name="Blueberries", opacity=0.45)

    def refresh_ui() -> None:
        path = image_paths[state["idx"]]
        count = int(len(np.unique(labels_layer.data)) - 1)
        h, w = img_layer.data.shape[:2]
        labels_layer.brush_size = max(10, min(h, w) // 80)
        labels_layer.selected_label = int(labels_layer.data.max()) + 1
        labels_layer.mode = "paint"
        viewer.title = f"[{state['idx'] + 1}/{len(image_paths)}] {path.name} — {count} berries"
        viewer.reset_view()

    def save_current() -> None:
        path = image_paths[state["idx"]]
        out_path = args.masks / f"{path.stem}.png"
        mask = labels_layer.data.astype(np.uint8)
        cv2.imwrite(str(out_path), mask)
        count = int(len(np.unique(mask)) - 1)
        msg = f"Saved {out_path.name} ({count} berries)"
        viewer.status = msg
        print(msg)

    def go_to(new_idx: int) -> None:
        save_current()
        state["idx"] = new_idx % len(image_paths)
        path = image_paths[state["idx"]]
        rgb = load_rgb(path)
        mask = load_or_create_mask(args.masks / f"{path.stem}.png", rgb.shape[:2])
        img_layer.data = rgb
        labels_layer.data = mask
        refresh_ui()

    @viewer.bind_key("Shift-S")
    def _save(_viewer) -> None:
        save_current()

    @viewer.bind_key("Shift-Right")
    def _next(_viewer) -> None:
        go_to(state["idx"] + 1)

    @viewer.bind_key("Shift-Left")
    def _prev(_viewer) -> None:
        go_to(state["idx"] - 1)

    refresh_ui()
    napari.run()
    save_current()


if __name__ == "__main__":
    main()