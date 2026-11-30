# Retinal Blood Vessel Segmentation on DRIVE

Binary, pixel-wise segmentation of retinal blood vessels in colour fundus photographs (DRIVE dataset). We compare a U-Net trained from scratch (baseline), a residual U-Net, CLAHE contrast enhancement and three U-Nets with ImageNet-pretrained encoders (ResNet-18, MobileNetV2, EfficientNet-B0), with image-level 5-fold cross-validation, a validation split for model selection and a separate test fold.

**Team:** Mariami Tchikadze (lead), Berke Aytar, Ege Arda Midilli. The full report (`report/`) contains the task allocation and individual contributions.

**Final model:** U-Net + EfficientNet-B0 encoder, fully fine-tuned (test Dice 0.793, IoU 0.661). The scratch U-Net is almost as good (Dice 0.790) with 8.5× fewer parameters.

---

## 1. Quick start: demo on an unseen image (about 5 minutes)

Tested from a clean clone with Python 3.13 on CPU (Linux). No GPU and no DRIVE training data are needed for the demo.

```bash
git clone https://github.com/Lmlonr/drive-vessel-segmentation.git
cd drive-vessel-segmentation
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact versions: requirements-lock.txt

# put an image from the official DRIVE test set into data/test/ (see Section 2); these were never used in development
python3 src/demo.py --image data/test/images/01_test.tif --fov data/test/mask/01_test_mask.gif
# without a FOV mask the field of view is estimated automatically
python3 src/demo.py --image path/to/fundus.png
# the small scratch U-Net instead of the final model
python3 src/demo.py --image path/to/fundus.png --model unet
```

The demo loads the saved model from `models/`, applies the same preprocessing as in training, predicts the vessel probability with sliding 48 × 48 windows and writes three files to `demo_output/`:

* `<name>_overlay.png` – predicted vessels in green over the image
* `<name>_mask.png` – binary vessel mask (threshold 0.5)
* `<name>_panel.png` – image | probability map | overlay

Images of another size are resized to 565 × 584 for the model (bilinear) and the mask is resized back with nearest-neighbour interpolation.

| Saved model | File | Parameters | Notes |
|---|---|---|---|
| U-Net + EfficientNet-B0 (final) | `models/final_efficientnet_b0.pt` | 4.08 M | fold-1 model, best validation checkpoint (epoch 7, val Dice 0.796) |
| U-Net from scratch | `models/unet_scratch.pt` | 0.48 M | fold-1 model, best validation checkpoint (epoch 6, val Dice 0.784) |

## 2. Data

DRIVE (Digital Retinal Images for Vessel Extraction): https://drive.grand-challenge.org/ – Staal et al., IEEE TMI 23(4), 2004. Registration is required; the data are for research and teaching and must be cited. The images are **not** included in this repository. Place them like this:

```
data/training/images/21_training.tif ... 40_training.tif      # 20 labelled images used for all experiments
data/training/1st_manual/21_manual1.gif ... 40_manual1.gif
data/training/mask/21_training_mask.gif ... 40_training_mask.gif
data/test/images/01_test.tif ...                             # only for the demo (no labels needed)
data/test/mask/01_test_mask.gif ...
```

**Subset:** only the 20 labelled training images (ids 21–40) are used for training, validation and testing, because the challenge does not release the test labels.

**Preprocessing:** green channel → (optional CLAHE, clip 2.0, 8 × 8 tiles) → z-score inside the FOV, background 0; native size 584 × 565, no resizing. Pretrained encoders receive the same channel replicated to 3 channels.

**Partitions (reproducible):** `results/folds.json` – 5 folds of 4 images, split by image with seed 0, before any patch is cut. Inside each fold 3 of the 16 development images are a validation set (seed 1000 + fold, `src/validate.py::inner_split`); validation picks epochs and checkpoints, and the 4 test images are only used for the final evaluation.

| Fold | Test images | Validation images |
|---|---|---|
| 1 | 26, 32, 38, 39 | 23, 27, 36 |
| 2 | 22, 24, 27, 35 | 21, 23, 34 |
| 3 | 21, 30, 34, 40 | 25, 28, 39 |
| 4 | 25, 28, 29, 36 | 32, 37, 39 |
| 5 | 23, 31, 33, 37 | 30, 32, 36 |

## 3. Pretrained weights

The three encoders use ImageNet-1k weights from `timm` (official GitHub releases). Download them into `weights/` before training a pretrained model (not needed for the demo, because the fine-tuned weights are in the checkpoint):

```bash
mkdir -p weights && cd weights
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth
cd ..
```

## 4. Reproducing the experiments

All runs are CPU-only; times are for a 4-core CPU.

```bash
python3 src/explore_data.py                        # dataset statistics and quality checks (Sec. 3)
python3 src/check_preprocessing.py                 # preprocessing checks + figure (Sec. 5.1)

# main experiment: U-Net / residual U-Net x raw / CLAHE, 5 folds (about 1.5 h)
python3 src/vrs.py run --epochs 8 --patches 6400
python3 src/analyze.py                             # tables and figures of Sec. 6.1-6.3
for c in unet_raw unet_clahe resunet_raw resunet_clahe; do python3 src/validate.py --cfg $c; done
python3 src/validate.py --summary                  # nested validation, Sec. 6.4

# baseline with curves and best checkpoints (about 15 min)
python3 src/baseline.py sanity
for k in 0 1 2 3 4; do python3 src/baseline.py train --fold $k; done
python3 src/baseline.py summary                    # Sec. 5.3

# pretrained encoders, full fine-tuning (about 70 min)
for e in resnet18 mobilenetv2 efficientnet_b0; do for k in 0 1 2 3 4; do python3 src/pretrained.py train --enc $e --fold $k; done; done
python3 src/pretrained.py summary                  # Sec. 6.5

# frozen -> fine-tuned transfer learning and one-factor improvements (about 1.5-2 h)
for e in resnet18 mobilenetv2 efficientnet_b0; do for k in 0 1 2 3 4; do python3 src/experiments.py tl --enc $e --fold $k; done; done
for v in aug pw3 tversky; do for k in 0 1 2 3 4; do python3 src/experiments.py imp --var $v --fold $k; done; done
python3 src/experiments.py summary                 # Sec. 6.6

# final test evaluation of the final models (needs the release checkpoints, see Sec. 5)
python3 src/final_eval.py                          # Sec. 6.7
```

Settings used in the report: 48 × 48 patches, 8 epochs × 6,400 patches, batch 64, Adam with one-cycle learning rate (max 2e-3), BCE + soft Dice, threshold 0.5, seeds as above.

## 5. Checkpoints and experiment records

* `models/` – the two demo models (final model and scratch U-Net).
* `results/baseline/checkpoints/` – all 5 fold checkpoints of the scratch U-Net.
* The 5-fold checkpoints of the three pretrained models (15 files, 186 MB zipped) are in the GitHub release [v1.0-checkpoints](https://github.com/Lmlonr/drive-vessel-segmentation/releases/tag/v1.0-checkpoints). They are needed by `src/final_eval.py`:

  ```bash
  curl -LO https://github.com/Lmlonr/drive-vessel-segmentation/releases/download/v1.0-checkpoints/final_checkpoints_pretrained.1.zip
  unzip final_checkpoints_pretrained.1.zip            # creates pretrained/
  mkdir -p results/pretrained/checkpoints && mv pretrained/*.pt results/pretrained/checkpoints/ && rmdir pretrained
  ```

  (The repository is private, so the download needs a GitHub account with access; otherwise download the file from the release page in the browser.)
* The checkpoints of the rubric-8 experiments are not published; they can be regenerated with the commands above.
* Every experiment keeps its records in `results/`: fold assignment, per-epoch histories (`*history*.json`), training logs, per-image metrics and summary tables.

## 6. Repository layout

| Path | Contents |
|---|---|
| `src/vrs.py` | Preprocessing, patch sampling, U-Net / residual U-Net, training, cross-validation |
| `src/explore_data.py` | Dataset exploration and integrity checks |
| `src/check_preprocessing.py` | Preprocessing verification and figure |
| `src/validate.py` | Nested validation split; epoch and threshold selection |
| `src/baseline.py` | Baseline U-Net: sanity trial, training curves, best checkpoint |
| `src/pretrained.py` | U-Net with ImageNet-pretrained encoders (smp + timm) |
| `src/experiments.py` | Frozen → fine-tuned transfer learning; augmentation, class weighting, Tversky loss |
| `src/final_eval.py` | Final test evaluation, size and timing, error-analysis figures |
| `src/analyze.py` | Tables and figures of the main experiment |
| `src/demo.py` | Demo on an unseen image |
| `models/` | Saved final models for the demo |
| `results/` | Partitions, metrics, histories, logs, summary tables |
| `figures/` | All figures of the report |
| `report/` | Report (Markdown and PDF) |
| `slides/` | Presentation slides |

## 7. Acknowledgements

* **Dataset:** DRIVE – J. Staal, M. D. Abràmoff, M. Niemeijer, M. A. Viergever, B. van Ginneken, "Ridge-based vessel segmentation in color images of the retina", IEEE Transactions on Medical Imaging 23(4), 501–509, 2004.
* **Pretrained models:** ImageNet-1k weights from `timm` (R. Wightman, PyTorch Image Models, https://github.com/huggingface/pytorch-image-models), for ResNet-18 (He et al., 2016), MobileNetV2 (Sandler et al., 2018) and EfficientNet-B0 (Tan & Le, 2019).
* **Libraries:** PyTorch, segmentation_models_pytorch (P. Iakubovskii, https://github.com/qubvel-org/segmentation_models.pytorch) for the U-Net decoder with pretrained encoders, OpenCV (CLAHE), scikit-image, SciPy, scikit-learn, NumPy, pandas, Matplotlib.
* **Method:** U-Net – O. Ronneberger, P. Fischer, T. Brox, MICCAI 2015.
* **AI assistance:** parts of the code and the report text were written with the help of Claude (Anthropic); see the report for the declaration.
