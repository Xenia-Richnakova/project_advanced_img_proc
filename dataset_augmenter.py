"""Napari tool for creating cropped and rotated muffin dataset images.

Run with::

    python dataset_augmenter.py

The tool reads source images from ``dataset`` by default.  For every source
image it prepares a square crop around the muffin.  The crop position, size,
and rotation can be adjusted in the dock widget.  Pressing Save writes the
current view as ``NN_count.jpg`` and keeps the same source image selected, so
multiple augmented examples can be created from one photograph.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import napari
import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
GENERATED_NAME = re.compile(r"^\d+_\d+\.jpg$", re.IGNORECASE)
Crop = Tuple[int, int, int]


class MuffinDatasetAugmenter:
    """Review, crop, rotate, and save augmented muffin images."""

    def __init__(self, viewer: napari.Viewer, initial_folder: Optional[Path] = None) -> None:
        self.viewer = viewer
        self.folder: Optional[Path] = None
        self.images: List[Path] = []
        self.index = 0
        self.source: Optional[np.ndarray] = None
        self.crop: Crop = (0, 0, 100)
        self.output_number = 1

        self.file_label = QLabel("Choose a dataset folder to begin.")
        self.file_label.setWordWrap(True)
        self.status = QLabel("")
        self.status.setWordWrap(True)

        choose_button = QPushButton("Choose dataset folder…")
        choose_button.clicked.connect(self.choose_folder)

        self.x_box = QSpinBox()
        self.y_box = QSpinBox()
        for box in (self.x_box, self.y_box):
            box.valueChanged.connect(self.update_crop_from_controls)

        self.size_slider = QSlider()
        self.size_slider.setOrientation(Qt.Horizontal)
        self.size_slider.valueChanged.connect(self.update_crop_from_controls)
        self.size_label = QLabel("100 px")
        self.size_slider.valueChanged.connect(lambda value: self.size_label.setText(f"{value} px"))

        self.angle_slider = QSlider()
        self.angle_slider.setOrientation(Qt.Horizontal)
        self.angle_slider.setRange(-180, 180)
        self.angle_slider.setValue(0)
        self.angle_slider.valueChanged.connect(self.update_preview)
        self.angle_label = QLabel("0°")
        self.angle_slider.valueChanged.connect(lambda value: self.angle_label.setText(f"{value}°"))

        self.count_box = QSpinBox()
        self.count_box.setRange(0, 9999)
        self.count_box.setToolTip("Number of visible blueberries in the saved crop.")

        form = QFormLayout()
        form.addRow("Crop center X:", self.x_box)
        form.addRow("Crop center Y:", self.y_box)
        size_row = QHBoxLayout()
        size_row.addWidget(self.size_slider)
        size_row.addWidget(self.size_label)
        form.addRow("Square size:", size_row)

        rotation_row = QHBoxLayout()
        rotation_row.addWidget(self.angle_slider)
        rotation_row.addWidget(self.angle_label)
        form.addRow("Rotation:", rotation_row)
        form.addRow("Blueberry count:", self.count_box)

        save_button = QPushButton("Save current crop")
        save_button.setStyleSheet("background-color: #b7e4c7; font-weight: bold;")
        save_button.clicked.connect(self.save_current)

        previous_button = QPushButton("Previous image")
        previous_button.clicked.connect(self.previous_image)
        next_button = QPushButton("Next image")
        next_button.clicked.connect(self.next_image)

        navigation_row = QHBoxLayout()
        navigation_row.addWidget(previous_button)
        navigation_row.addWidget(next_button)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(choose_button)
        layout.addWidget(self.file_label)
        layout.addLayout(form)
        layout.addWidget(save_button)
        layout.addLayout(navigation_row)
        layout.addWidget(self.status)
        layout.addStretch()
        self.viewer.window.add_dock_widget(widget, area="right", name="Dataset augmenter")

        self.viewer.bind_key("Control-S")(lambda _event: self.save_current())
        self.viewer.bind_key("Right")(lambda _event: self.next_image())
        self.viewer.bind_key("Left")(lambda _event: self.previous_image())

        if initial_folder is not None and initial_folder.is_dir():
            self.load_folder(initial_folder)

    def choose_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(None, "Select folder with muffin photos")
        if selected:
            self.load_folder(Path(selected))

    def load_folder(self, folder: Path) -> None:
        self.folder = folder
        self.images = sorted(
            (
                path
                for path in folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
                and not GENERATED_NAME.match(path.name)
            ),
            key=lambda path: path.name.lower(),
        )
        self.index = 0
        self.output_number = self.next_output_number(folder / "dataset_updated")
        if not self.images:
            self.file_label.setText("No source images found in this folder.")
            self.status.setText("")
            self.viewer.layers.clear()
            return
        self.show_current()

    @staticmethod
    def next_output_number(folder: Path) -> int:
        numbers = []
        for path in folder.glob("*.jpg"):
            match = GENERATED_NAME.match(path.name)
            if match:
                numbers.append(int(path.stem.split("_", 1)[0]))
        return max(numbers, default=0) + 1

    def show_current(self) -> None:
        if not self.images or self.index >= len(self.images):
            self.viewer.layers.clear()
            self.file_label.setText("Finished — all source images reviewed.")
            self.status.setText("")
            return

        path = self.images[self.index]
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            self.status.setText(f"Could not read {path.name}.")
            return

        self.source = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.crop = self.initial_crop(self.source)
        self.angle_slider.setValue(0)
        self.count_box.setValue(0)
        self.set_crop_controls()
        self.file_label.setText(f"{self.index + 1} / {len(self.images)}\n{path.name}")
        self.update_preview()

    @staticmethod
    def initial_crop(image: np.ndarray) -> Crop:
        """Estimate a square covering the muffin, with a centered fallback."""
        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([0, 20, 0], np.uint8), np.array([179, 255, 245], np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            x, y, box_width, box_height = cv2.boundingRect(max(contours, key=cv2.contourArea))
            size = int(max(box_width, box_height) * 1.25)
            center_x = x + box_width // 2
            center_y = y + box_height // 2
        else:
            size = int(min(width, height) * 0.8)
            center_x, center_y = width // 2, height // 2

        size = max(32, min(size, width, height))
        half = size // 2
        center_x = max(half, min(center_x, width - half))
        center_y = max(half, min(center_y, height - half))
        return center_x, center_y, size

    def set_crop_controls(self) -> None:
        if self.source is None:
            return
        height, width = self.source.shape[:2]
        center_x, center_y, size = self.crop
        for box in (self.x_box, self.y_box):
            box.blockSignals(True)
        self.size_slider.blockSignals(True)
        self.x_box.setRange(0, width - 1)
        self.y_box.setRange(0, height - 1)
        self.size_slider.setRange(32, min(width, height))
        self.x_box.setValue(center_x)
        self.y_box.setValue(center_y)
        self.size_slider.setValue(size)
        self.size_label.setText(f"{size} px")
        for box in (self.x_box, self.y_box):
            box.blockSignals(False)
        self.size_slider.blockSignals(False)

    def update_crop_from_controls(self) -> None:
        if self.source is None:
            return
        height, width = self.source.shape[:2]
        size = min(self.size_slider.value(), width, height)
        half = size // 2
        center_x = max(half, min(self.x_box.value(), width - half))
        center_y = max(half, min(self.y_box.value(), height - half))
        self.crop = (center_x, center_y, size)
        self.update_preview()

    def current_crop_image(self) -> Optional[np.ndarray]:
        if self.source is None:
            return None
        center_x, center_y, size = self.crop
        matrix = cv2.getRotationMatrix2D((center_x, center_y), self.angle_slider.value(), 1.0)
        rotated = cv2.warpAffine(
            self.source,
            matrix,
            (self.source.shape[1], self.source.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        half = size // 2
        return rotated[center_y - half : center_y - half + size, center_x - half : center_x - half + size].copy()

    def update_preview(self) -> None:
        crop = self.current_crop_image()
        if crop is None:
            return
        self.viewer.layers.clear()
        self.viewer.add_image(crop, name="Current crop", rgb=True)
        self.status.setText(f"Next output: {self.output_number:02d}_{self.count_box.value()}.jpg")

    def save_current(self) -> None:
        if self.folder is None or self.source is None:
            self.status.setText("Choose a dataset folder first.")
            return
        crop = self.current_crop_image()
        if crop is None:
            return

        output_folder = self.folder / "dataset_updated"
        output_folder.mkdir(parents=True, exist_ok=True)
        destination = output_folder / f"{self.output_number:02d}_{self.count_box.value()}.jpg"
        if destination.exists():
            QMessageBox.warning(None, "File already exists", f"Choose another output number; {destination.name} already exists.")
            self.output_number += 1
            self.update_preview()
            return

        success = cv2.imwrite(str(destination), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            QMessageBox.critical(None, "Save failed", f"Could not save {destination}.")
            return
        self.status.setText(f"Saved {destination.name}. You can change the crop or rotation and save again.")
        self.output_number += 1
        self.update_preview()

    def next_image(self) -> None:
        if self.images and self.index < len(self.images) - 1:
            self.index += 1
            self.show_current()

    def previous_image(self) -> None:
        if self.images and self.index > 0:
            self.index -= 1
            self.show_current()


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = napari.Viewer(title="Muffin dataset augmenter")
    MuffinDatasetAugmenter(viewer, Path(__file__).parent / "dataset")
    napari.run()


if __name__ == "__main__":
    main()
