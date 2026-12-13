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

## Blueberry detector

The object-oriented [blueberry_detector.py](./blueberry_detector.py) detects
blueberry-like blue/purple regions using HSV segmentation, morphology and
contour filtering.

Run the visual demo:

```bash
python blueberry_detector.py --image path/to/muffin.jpg
```

For evaluation, create `ground_truth.csv`:

```csv
image,count
01_OK.jpg,7
02_ERROR.jpg,3
```

Then run:

```bash
python blueberry_detector.py --folder dataset --ground-truth ground_truth.csv
```

Useful experiment parameters are `--hue-min`, `--hue-max`, `--min-area`,
`--max-area`, `--min-circularity` and `--kernel`.

## Create Ground Truth images
```bash
python annotate_gt.py --images gt_images --masks gt_masks
```

## List ground truth masks
```bash
python -c "import cv2, numpy as np, pathlib; [print(p.name, np.unique(cv2.imread(str(p), -1))) for p in sorted(pathlib.Path('gt_masks').glob('*.png'))]"
```


# 1. Algorithm

## Evaluation with metrics IoU, mAP, Accuracy
```bash
python evaluate_gt.py --images gt_images --masks gt_masks --csv results_alg1.csv
```

## Evalution graph
```bash
python plot_comparison.py \
  --files ./evaluation/Algorithm1/results_alg1_params_1.txt ./evaluation/Algorithm1/results_alg1_params_2.txt ./evaluation/Algorithm1/results_alg1_params_3.txt \
  --labels "Config 1 (Baseline)" "Config 2 (Tuned)" "Config 3 (Recall)" \
  --output parameter_comparison.png
```  

# 2. Algorithm
## Try on single one
```bash
python blueberry_detector_alg2.py --image gt_images/75_4.jpg --verbose
```

## Create masks
```bash
python blueberry_detector_alg2.py --folder gt_images --save-masks alg2_masks
```

## Evaluate
```bash
python evaluate_gt.py --images gt_images --masks gt_masks --pred-masks alg2_masks --csv results_alg2.csv | tee results_alg2_summary.txt
```

## See results
```bash
.venv/bin/python batch_blueberry_results_alg2.py \
    --input dataset_updated \
    --match-folder gt_images \
    --output results_alg2 \
    --no-viewer
```

## Evalution graph
```bash
python plot_comparison.py \
  --files ./evaluation/Algorithm2/results_alg2_params_1.txt ./evaluation/Algorithm2/results_alg2_params_2.txt ./evaluation/Algorithm2/results_alg2_params_3.txt \
  --labels "Config 1" "Config 2" "Config 3" \
  --output parameter_comparison.png
```

## Comparison of 2 best tries from both algorithms
```bash
python plot_best_comparison.py
```