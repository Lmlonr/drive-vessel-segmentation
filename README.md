# Retinal Blood Vessel Segmentation on DRIVE

U-Net vs. residual U-Net, with and without CLAHE contrast enhancement, evaluated with image-level 5-fold cross-validation on the 20 labelled DRIVE training images.

**Team:** Mariami Tchikadze (lead), Berke Aytar, Ege Arda Midilli. See `report/` for the full report, including task allocation and individual contributions.

## Repository layout

| Folder | Contents |
|---|---|
| `src/vrs.py` | Preprocessing, patch sampling, U-Net / residual U-Net, training and cross-validation |
| `src/explore_data.py` | Dataset exploration and quality checks (counts, class balance, duplicates, image–mask match) |
| `src/check_preprocessing.py` | Preprocessing checks (normalisation, image–mask consistency under augmentation) and figure |
| `src/baseline.py` | Baseline U-Net: sanity trial, training with train/val curves, best checkpoint by validation Dice |
| `src/pretrained.py` | U-Net with ImageNet-pretrained encoders (ResNet-18, MobileNetV2, EfficientNet-B0), same protocol as the baseline |
| `src/experiments.py` | Two-stage transfer learning (frozen encoder, then fine-tuning later blocks) and one-factor improvements (augmentation, class weighting, Tversky loss) |
| `src/final_eval.py` | Final test evaluation of the final models (Dice, IoU, width-stratified sensitivity, size, inference time) and error-analysis figures |
| `src/validate.py` | Nested validation: 13 train / 3 validation images inside each fold, epoch and threshold selection |
| `src/analyze.py` | Metrics tables, vessel-width analysis, statistical tests, figures |
| `results/` | Fold assignment, per-image metrics, summary tables, training log |
| `figures/` | Figures used in the report |
| `report/` | Report (Markdown and PDF) |
| `data/` | Not included; see below |

## Data

The DRIVE images are **not** included in this repository. Download the dataset from the official DRIVE challenge page (https://drive.grand-challenge.org/) and place the training set so that the folder looks like this:

```
data/training/images/21_training.tif ... 40_training.tif
data/training/1st_manual/21_manual1.gif ... 40_manual1.gif
data/training/mask/21_training_mask.gif ... 40_training_mask.gif
```

## Setup

```bash
pip install numpy opencv-python torch pillow pandas matplotlib scipy scikit-image scikit-learn segmentation-models-pytorch timm
```

## Data partitions

Image-level 5-fold cross-validation on the 20 labelled training images (`results/folds.json`). Inside each fold, 3 of the 16 development images are a validation set for epoch and threshold selection; the 4 test images are used only for the final evaluation. Patches are extracted after the split, from training images only.

## Pretrained weights

`src/pretrained.py` expects the timm ImageNet weight files in `weights/` (not committed):

```
mkdir -p weights && cd weights
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth
```

## Checkpoints

Only the baseline checkpoints (`results/baseline/checkpoints/`, about 2 MB each) are kept in git. The checkpoints of the pretrained and rubric-8 models (about 13–16 MB each) are not committed; they can be reproduced with the commands below.

## Running

```bash
python3 src/explore_data.py                        # dataset statistics and checks
python3 src/check_preprocessing.py                 # preprocessing checks and figure
python3 src/baseline.py sanity                     # small trial: shapes, labels, loss, output format
for k in 0 1 2 3 4; do python3 src/baseline.py train --fold $k; done
python3 src/baseline.py summary                    # curves figure, results/baseline/baseline_summary.csv
for e in resnet18 mobilenetv2 efficientnet_b0; do for k in 0 1 2 3 4; do python3 src/pretrained.py train --enc $e --fold $k; done; done
python3 src/pretrained.py summary                  # results/pretrained/comparison.csv
for e in resnet18 mobilenetv2 efficientnet_b0; do for k in 0 1 2 3 4; do python3 src/experiments.py tl --enc $e --fold $k; done; done
for v in aug pw3 tversky; do for k in 0 1 2 3 4; do python3 src/experiments.py imp --var $v --fold $k; done; done
python3 src/experiments.py summary                 # results/experiments/summary.csv
python3 src/final_eval.py                          # results/final/, figures fig7-fig9
python3 src/vrs.py run --epochs 8 --patches 6400   # 4 configurations x 5 folds, writes to results/
python3 src/analyze.py                             # tables and figures, writes to results/ and figures/
for c in unet_raw unet_clahe resunet_raw resunet_clahe; do python3 src/validate.py --cfg $c; done
python3 src/validate.py --summary                  # results/validation_selection.csv
```

The settings above are the ones used in the report (8 epochs, 6,400 patches per epoch, seed 0 for the fold split).
