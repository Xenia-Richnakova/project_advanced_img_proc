"""Napari helper for reviewing muffin photos and renaming them.

Run with::

    python muffin_renamer.py

The original image is renamed immediately after pressing OK or ERROR.  The
script never overwrites an existing file.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import napari
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


class MuffinRenamer:
    """Review images in a folder and rename them as NN_OK/ERROR.ext."""

    def __init__(self, viewer: napari.Viewer) -> None:
        self.viewer = viewer
        self.folder: Optional[Path] = None
        self.images: List[Path] = []
        self.index = 0
        self.start_number = 1
        self.history: List[Tuple[int, Path, Path]] = []

        self.status = QLabel("Choose a folder to begin.")
        self.status.setWordWrap(True)
        self.file_label = QLabel("")
        self.file_label.setWordWrap(True)

        choose_button = QPushButton("Choose image folder…")
        choose_button.clicked.connect(self.choose_folder)

        self.number_box = QSpinBox()
        self.number_box.setRange(0, 999999)
        self.number_box.setValue(1)
        self.number_box.setToolTip("Number used for the first image (for example 2 -> 02_OK.jpg).")
        self.number_box.valueChanged.connect(self.update_number)

        number_row = QHBoxLayout()
        number_row.addWidget(QLabel("First number:"))
        number_row.addWidget(self.number_box)
        number_row.addStretch()

        ok_button = QPushButton("OK  (O)")
        ok_button.setStyleSheet("background-color: #b7e4c7; font-weight: bold;")
        ok_button.clicked.connect(lambda: self.classify("OK"))

        error_button = QPushButton("ERROR  (E)")
        error_button.setStyleSheet("background-color: #f7b2ad; font-weight: bold;")
        error_button.clicked.connect(lambda: self.classify("ERROR"))

        skip_button = QPushButton("Skip  (S)")
        skip_button.clicked.connect(self.next_image)

        previous_button = QPushButton("Previous  (←)")
        previous_button.clicked.connect(self.previous_image)

        undo_button = QPushButton("Undo last rename")
        undo_button.clicked.connect(self.undo_last)

        button_row = QHBoxLayout()
        for button in (ok_button, error_button, skip_button):
            button_row.addWidget(button)

        navigation_row = QHBoxLayout()
        navigation_row.addWidget(previous_button)
        navigation_row.addWidget(undo_button)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(choose_button)
        layout.addLayout(number_row)
        layout.addWidget(self.file_label)
        layout.addLayout(button_row)
        layout.addLayout(navigation_row)
        layout.addWidget(self.status)
        layout.addStretch()
        self.viewer.window.add_dock_widget(widget, area="right", name="Muffin renamer")

        self.viewer.bind_key("o")(lambda _event: self.classify("OK"))
        self.viewer.bind_key("e")(lambda _event: self.classify("ERROR"))
        self.viewer.bind_key("s")(lambda _event: self.next_image())
        self.viewer.bind_key("Left")(lambda _event: self.previous_image())
        self.viewer.bind_key("Right")(lambda _event: self.next_image())

    def update_number(self, value: int) -> None:
        self.start_number = value
        self.update_status()

    def choose_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(None, "Select folder with muffin photos")
        if not selected:
            return
        self.folder = Path(selected)
        self.images = sorted(
            (path for path in self.folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.lower(),
        )
        self.index = 0
        self.history.clear()
        if not self.images:
            self.status.setText("No supported images found in that folder.")
            self.file_label.setText("")
            return
        self.show_current()

    def show_current(self) -> None:
        if not self.images or self.index >= len(self.images):
            self.viewer.layers.clear()
            self.file_label.setText("Finished — all images have been reviewed.")
            self.status.setText("You can choose another folder to start again.")
            return

        path = self.images[self.index]
        self.viewer.layers.clear()
        try:
            self.viewer.open(str(path), stack=False)
        except Exception as exc:  # noqa: BLE001 - display a useful UI error
            self.status.setText(f"Could not open {path.name}: {exc}")
            return
        self.file_label.setText(f"{self.index + 1} / {len(self.images)}\n{path.name}")
        self.update_status()

    def update_status(self) -> None:
        if self.images and self.index < len(self.images):
            number = self.start_number + self.index
            self.status.setText(f"New name will be: {number:02d}_OK.jpg or {number:02d}_ERROR.jpg")

    def classify(self, label: str) -> None:
        if not self.images or self.index >= len(self.images):
            return
        source = self.images[self.index]
        number = self.start_number + self.index
        destination = source.with_name(f"{number:02d}_{label}{source.suffix.lower()}")

        if destination.exists() and destination != source:
            QMessageBox.warning(
                None,
                "File already exists",
                f"I did not rename this image because this file already exists:\n{destination.name}",
            )
            return

        try:
            source.rename(destination)
        except OSError as exc:
            QMessageBox.critical(None, "Rename failed", str(exc))
            return

        self.history.append((self.index, source, destination))
        self.images[self.index] = destination
        self.status.setText(f"Renamed to {destination.name}")
        self.index += 1
        self.show_current()

    def next_image(self) -> None:
        if self.images and self.index < len(self.images):
            self.index += 1
            self.show_current()

    def previous_image(self) -> None:
        if self.images and self.index > 0:
            self.index -= 1
            self.show_current()

    def undo_last(self) -> None:
        if not self.history:
            self.status.setText("Nothing to undo.")
            return
        image_index, old_path, new_path = self.history.pop()
        if not new_path.exists() or old_path.exists():
            self.status.setText("Could not undo: one of the files has changed outside this tool.")
            return
        try:
            new_path.rename(old_path)
        except OSError as exc:
            QMessageBox.critical(None, "Undo failed", str(exc))
            return
        self.images[image_index] = old_path
        self.index = image_index
        self.show_current()
        self.status.setText(f"Restored {old_path.name}")


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = napari.Viewer(title="Muffin renamer")
    MuffinRenamer(viewer)
    napari.run()


if __name__ == "__main__":
    main()
