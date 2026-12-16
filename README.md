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

## Create Ground Truth images
```bash
python annotate_gt.py --images gt_images --masks gt_masks
```

## List ground truth masks
```bash
python -c "import cv2, numpy as np, pathlib; [print(p.name, np.unique(cv2.imread(str(p), -1))) for p in sorted(pathlib.Path('gt_masks').glob('*.png'))]"
```


# 1. Algorithm

## Try on a single image
```bash
python ALG1_blueberry_detector.py --image gt_images/75_4.jpg
```

Napari opens with the original image, the muffin region, the raw mask, the
cleaned blueberry mask and the final detections. The cleaned mask is shown as
a colored labels layer, like the masks created by `annotate_gt.py`.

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

## See visually the results
```bash
python batch_blueberry_results.py --input gt_images --output results_ALG1 --no-viewer
```

# 2. Algorithm
## Try on single one
```bash
python ALG2_blueberry_detector.py --image gt_images/75_4.jpg --verbose
```

## See visually the results
```bash
python batch_blueberry_results_alg2.py --no-viewer
```

## Create masks
```bash
python ALG2_blueberry_detector.py --folder gt_images --save-masks alg2_masks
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
