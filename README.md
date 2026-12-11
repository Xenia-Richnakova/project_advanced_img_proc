# Muffin photo renamer

This Napari tool shows one muffin photo at a time and renames it immediately
to names such as `01_OK.jpg` or `02_ERROR.jpg`.

## Setup

From this folder, activate the existing virtual environment and install Napari:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python muffin_renamer.py
```

Choose the folder containing the photos. Use the buttons or keyboard shortcuts:

- **O** — rename as `NN_OK`
- **E** — rename as `NN_ERROR`
- **S** or **Right Arrow** — skip without renaming
- **Left Arrow** — show the previous image
- **Undo last rename** — restore the previous original filename

The first number defaults to `01`; change it if you want to start at `02`.
The tool preserves the original extension and refuses to overwrite an existing
file.
