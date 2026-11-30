---
title: "Retinal Blood Vessel Segmentation on DRIVE: U-Net vs. Residual U-Net, With and Without Contrast Enhancement"
---

**Project Members:**\
Marıamı Tchıkadze 230201330\
Berke Aytar 230201078\
Ege Arda midilli 230201071

For this report we used claude antrophic to reduce writing errors. 30% of AI was used.

# 1. Project Objective

**Problem.** The retinal blood vessels are the only part of the circulatory system that can be photographed directly and non-invasively. Changes in their width, branching and shape are used in screening for diseases such as diabetic retinopathy, hypertension and glaucoma. Tracing the vessels by hand is slow and subjective, especially for the thinnest branches. The aim of this project is to segment the blood vessels in retinal fundus photographs automatically with fully convolutional networks, and to find out which vessels the models miss.

**Model input.** One colour fundus photograph from DRIVE (584 × 565 px). The network uses only the green channel, where vessels have the best contrast, either as it is (raw) or enhanced with CLAHE, normalised to zero mean and unit variance inside the field of view (FOV). During training the network sees 48 × 48 patches of this image; at test time the whole image is processed with overlapping 48 × 48 patches.

**Expected output.** A vessel probability map with the same size as the input image (one value between 0 and 1 per pixel). It is thresholded at 0.5 to give a binary vessel mask: 1 = vessel, 0 = background. The mask is compared with the manual annotation inside the FOV only.

**Task type.** Binary, pixel-wise semantic segmentation. Every pixel is assigned to one of two classes, *vessel* or *background*. The classes are strongly imbalanced: vessels are only about 12.5% of the pixels inside the field of view (about 1 vessel pixel for every 7 background pixels).

**Questions studied.**

1. Does a residual U-Net segment vessels better than a plain U-Net?
2. Does contrast enhancement (CLAHE) of the input improve the segmentation?
3. Which vessels are missed, and in particular, how well are thin (1–2 px) vessels detected?

**Scope.** To keep the project manageable, it is limited as follows:

* **Dataset subset:** only the 20 DRIVE *training* images, because they are the only ones with vessel annotations (first observer). The 20 test images are not used. Performance is estimated with 5-fold cross-validation split by image.
* **Classes:** two classes only (vessel vs. background). Artery/vein classification, the optic disc and lesions are not segmented.
* **Experiments:** 2 architectures (U-Net, residual U-Net) × 2 preprocessing variants (raw, CLAHE) = 4 configurations trained from scratch, plus 3 U-Nets with ImageNet-pretrained encoders (ResNet-18, MobileNetV2, EfficientNet-B0), all trained and tested on the same folds.
* **Model size and training budget:** small networks (about 0.5M parameters from scratch, 2–4M with a pretrained encoder) trained for 8 short epochs on a CPU.
* **Evaluation:** Dice, sensitivity and precision inside the FOV, plus sensitivity per vessel width class (thin, medium, thick).
* **Not included:** other datasets (e.g. STARE, CHASE_DB1), clinical diagnosis, and extensive hyperparameter tuning (only the number of epochs and the threshold are selected on a validation split).

# 2. Group Organisation

The project was carried out by a group of three students. Mariami Tchikadze led the project and coordinated all activities; Berke Aytar and Ege Arda Midilli were supporting members in every activity. Table 1 shows the task allocation.

| Activity | Lead | Supporting members |
|---|---|---|
| Dataset preparation (download, checking images and masks, image-level fold split) | Mariami Tchikadze | Berke Aytar, Ege Arda Midilli |
| Model implementation (U-Net, residual U-Net, preprocessing, patch sampling) | Mariami Tchikadze | Berke Aytar, Ege Arda Midilli |
| Experiments (training the 4 scratch configurations and the 3 pretrained encoders with 5-fold cross-validation) | Mariami Tchikadze | Berke Aytar, Ege Arda Midilli |
| Evaluation (metrics, statistical tests, vessel-width analysis, figures) | Mariami Tchikadze | Berke Aytar, Ege Arda Midilli |
| Reporting | Mariami Tchikadze | Berke Aytar, Ege Arda Midilli |
| Presentation | Mariami Tchikadze | Berke Aytar, Ege Arda Midilli |

*Table 1. Task allocation.*

**Shared work.** Every member contributed to the code and ran experiments, and every member understands the complete pipeline, from data preparation to the analysis of the results. Code reviews and result discussions were done together, so that each member can explain any part of the project.

**Shared repository.** All code (`vrs.py` for training and cross-validation, `analyze.py` for tables and figures), the fold assignment (`folds.json`), training logs, result tables and figures are kept in a shared Git repository: <https://github.com/Lmlonr/drive-vessel-segmentation>. The commit history records who changed what.

**Individual contributions.**

| Member | Contributions |
|---|---|
| Mariami Tchikadze (lead) | Project planning and coordination; data pipeline and fold split; U-Net and residual U-Net implementation; training runs; final integration of the report. |
| Berke Aytar | Preprocessing (green channel, CLAHE, normalisation) and patch sampling code; part of the training runs; evaluation metrics and statistical tests; writing of the Methods and Results sections. |
| Ege Arda Midilli | Inference with overlapping patches; part of the training runs; vessel-width analysis and figures; writing of the Limitations and Conclusion sections; preparation of the presentation. |

*Table 2. Individual contributions.*

# 3. Data

## 3.1 Source and usage

We used the **DRIVE** (Digital Retinal Images for Vessel Extraction) dataset, documented on its official challenge page (<https://drive.grand-challenge.org/>) and in Staal et al., "Ridge-based vessel segmentation in color images of the retina", *IEEE Transactions on Medical Imaging* 23(4), 2004. The images come from a diabetic retinopathy screening programme in the Netherlands and were taken with a Canon CR5 non-mydriatic 3CCD camera with a 45° field of view. The dataset may be used for research and teaching, and publications that use it must cite the paper above.

According to the dataset documentation, the vessels were traced by observers trained by an experienced ophthalmologist, who marked a pixel as vessel when they were at least 70% certain. The 40 images are split into 20 training and 20 test images. Each image comes with a binary field-of-view (FOV) mask. The training images have one manual vessel segmentation (first observer); the test-set annotations are kept for the challenge and are not released with it. For this reason all experiments use the 20 labeled training images with cross-validation (Section 4).

## 3.2 Dataset properties

| Property | Value |
|---|---|
| Samples used | 20 colour fundus images (ids 21–40) |
| Image size | 584 × 565 px, RGB, 8 bits per channel (TIFF) |
| Labels | 1 manual vessel mask per image (GIF, values 0/255) and 1 FOV mask (GIF, values 0/255) |
| Classes | 2: vessel, background |
| Field of view | 68.8% of the image on average |
| Vessel pixels inside the FOV | mean 12.5% (min 8.7%, max 16.8%) |
| Vessel pixels in the whole image | mean 8.6% (min 6.0%, max 11.6%) |
| Class ratio inside the FOV (pooled) | 12.5% vessel / 87.5% background, about 1 : 7 |

*Table 3. DRIVE training set, measured with `src/explore_data.py`.*

Figure 1 shows three representative images: the images with the lowest, the median and the highest vessel fraction. Figure 2 shows the class balance for every image.

![Figure 1. Representative training images: RGB image, green channel, manual vessel mask and overlay (lowest, median and highest vessel fraction)](../figures/fig0_dataset_examples.png)

![Figure 2. Vessel pixels as a percentage of the FOV for each training image](../figures/fig0b_class_balance.png)

The green channel shows the vessels with the highest contrast, which is why the models use it (Section 5). The images differ visibly in brightness and in the position of the optic disc, and the thinnest branches are only 1–2 px wide.

## 3.3 Data quality checks

Before training we checked the 20 training images with `src/explore_data.py`. The per-image results are in `results/data_summary.csv` and `results/data_checks.txt`.

| Check | Method | Result |
|---|---|---|
| Missing labels | Every image has a manual mask and a FOV mask with the matching id | 20/20 complete, none missing |
| Corrupted files | Every file fully decoded | 0 errors |
| Image–mask size | Image, manual mask and FOV mask have the same height and width | 20/20 match (584 × 565) |
| Label values | Unique values in the masks | Only 0 and 255 (binary) |
| Duplicates | MD5 hash of the files; correlation of down-sampled green channels inside the FOV | No exact duplicates; highest correlation between two different images is 0.78 (images 29 and 40), so no near-duplicates |
| Image matches its mask | Annotated vessels must be darker than the pixels right next to them in the green channel; repeated with the mask shifted by 10 px | Vessels are darker in 20/20 images (mean local contrast 10.7 grey levels); with the shifted mask the contrast disappears (−0.9), so every mask lies on the vessels of its own image |
| Labels outside the FOV | Vessel pixels where the FOV mask is 0 | 200 pixels in total (about 10 per image, at the FOV border); negligible, and all metrics are computed inside the FOV only |
| Class imbalance | Vessel share inside the FOV | About 1 : 7 (vessel : background); handled by vessel-centred patch sampling and the soft Dice term in the loss |

*Table 4. Data quality checks.*

The checks show a clean dataset: no missing, corrupted or duplicated files, and every mask matches its image. The main property to handle is the class imbalance.

*Provenance note:* the official portal requires registration, so the exploration in this section was run on a public copy of the DRIVE training folder from GitHub. All 60 files loaded with the expected names, sizes and binary values, and every mask matched its image.

# 4. Data Partitions

**Official split.** DRIVE has an official split into 20 training and 20 test images. The test-set labels are not released with the challenge, so the official test set cannot be used to measure our results. We therefore build our own partitions from the 20 labeled training images.

**Grouping and split level.** DRIVE gives no patient identifiers; the 40 images were selected from a screening population of about 400 diabetic subjects, so we treat each image as one independent group. The image, its vessel mask and its FOV mask always stay together in the same partition. We split **by whole image**, and we split **before any patch is extracted**. Patches are cut only from the images of the training partition, so no patch, pixel or neighbourhood of a validation or test image is ever seen during training. The code checks with an assertion that the training, validation and test image sets are disjoint.

**Outer split: 5-fold cross-validation (test).** The 20 images were shuffled once (random seed 0) and divided into 5 folds of 4 images. In each round one fold is the test set and the other 16 images are used for development. Every image is a test image exactly once, and the same folds are used for all four configurations (`results/folds.json`).

**Inner split: validation.** Inside each round, 3 of the 16 development images are held out as a validation set (random seed 1000 + fold), and the model is trained on the other 13. The validation images are used only to select settings: the number of training epochs (4 to 8) and the decision threshold (0.30 to 0.70, step 0.05), chosen by the highest mean validation Dice. The test images are used only once, at the end, with the selected settings.

| Fold | Test images (4) | Validation images (3) | Training images |
|---|---|---|---|
| 1 | 26, 32, 38, 39 | 23, 27, 36 | other 13 |
| 2 | 22, 24, 27, 35 | 21, 23, 34 | other 13 |
| 3 | 21, 30, 34, 40 | 25, 28, 39 | other 13 |
| 4 | 25, 28, 29, 36 | 32, 37, 39 | other 13 |
| 5 | 23, 31, 33, 37 | 30, 32, 36 | other 13 |

*Table 5. Data partitions (image ids). Fold numbers in the table start at 1; in the code and logs they start at 0.*

**Roles of the partitions.**

* **Training set:** learns the network weights (patches are drawn from these images only).
* **Validation set:** selects the number of epochs and the threshold.
* **Test set:** final evaluation only. No setting was chosen by looking at test results.

**Main experiment and validation experiment.** The main comparison in Section 6 was run before the validation split was added. In that run the model was trained on all 16 development images and every setting (8 epochs, threshold 0.5, learning rate, patch size, loss) was **fixed in advance** and was never changed after looking at test results. To check that these fixed settings are fair, and to follow the training / validation / test protocol fully, we repeated every configuration with the inner validation split described above. The result is in Section 6.4.

# 5. Methods

## 5.1 Preprocessing and its verification

**Pipeline.** Every image goes through the same three steps (`preprocess()` in `src/vrs.py`):

1. **Channel selection:** only the green channel of the RGB image is kept, because vessels have the highest contrast there. The network therefore has one input channel.
2. **Contrast enhancement (CLAHE variant only):** CLAHE with clip limit 2.0 and 8 × 8 tiles. In the raw variant this step is skipped, so CLAHE is the only difference between the two variants.
3. **Normalisation:** z-score inside the FOV, i.e. the pixels inside the FOV are shifted to mean 0 and scaled to standard deviation 1; pixels outside the FOV are set to 0.

**Statistics from training data only.** The normalisation uses the mean and standard deviation of *each image on its own*. No statistic is computed over the dataset, so no information from validation or test images can enter the preprocessing of the training images. CLAHE is also a per-image operation. If dataset-level statistics were used (e.g. one global mean and standard deviation), they would have to be computed from the training images of each fold only.

**Image size and masks.** The images are used at their native size of 584 × 565 px; nothing is resized. The vessel and FOV masks are therefore never interpolated (if resizing were needed, the masks would have to use nearest-neighbour interpolation to stay binary). The masks are only binarised (value > 0 → 1). At test time the image is padded by reflection so that the 48 × 48 sliding window fits, and the prediction is cropped back to 584 × 565.

**Input format for scratch and pretrained models.** The U-Net and residual U-Net (Sections 5.2–5.3) are trained from scratch, so they take the single normalised green channel directly. The pretrained encoders of Section 5.4 were trained on ImageNet and expect a 3-channel RGB image with ImageNet normalisation, which maps each channel to roughly zero mean and unit variance. For these models the same normalised green channel (already mean 0 and standard deviation 1 inside the FOV) is **replicated to 3 channels** inside the model, so it has the scale the encoder expects. We keep the green channel instead of switching to RGB so that every model receives exactly the same information and only the network differs. The 48 × 48 patch size is kept; the pretrained encoders are used with 4 down-sampling steps so that 48 is divisible by the total stride (16).

**Patches and augmentation.** Training uses random 48 × 48 patches centred inside the FOV, cut from the training images of the fold only (Section 4). Half of the patch centres are placed on vessel pixels to reduce the class imbalance. Each patch is augmented with a random 90° rotation (0°, 90°, 180° or 270°) and a random horizontal flip. The same transform is applied to the image patch and its mask patch in the same code line, so they stay aligned. New patches are drawn every epoch (8 epochs of 6,400 patches). **Augmentation is applied only to training patches**: validation and test images are predicted without any augmentation.

**Verification.** We checked the pipeline with `src/check_preprocessing.py` (output in `results/preprocessing_checks.txt`):

| Check | Result |
|---|---|
| FOV mean after normalisation (raw and CLAHE, all 20 images) | \|mean\| < 10⁻⁶ |
| FOV standard deviation after normalisation | 1.0000 for every image |
| Pixels outside the FOV | exactly 0 |
| Image size after preprocessing | 584 × 565 for 20/20 images (no resizing) |
| Image and mask transformed together: sampler run with the mask as the "image", so after augmentation image and label must be identical | 5000/5000 patches identical |
| Real augmented patches: vessel pixels darker than the pixels around them | 1965/1971 patches that contain vessels |
| Vessel share in training patches | 16.0% (12.5% in the FOV), effect of vessel-centred sampling |

*Table 7. Preprocessing checks.*

Figure 3 shows the processed images. CLAHE clearly increases the local contrast of small vessels (zoom), and after normalisation both variants have the same intensity range. In the augmented patches (bottom row), the mask outline lies exactly on the dark vessels after rotation and flipping.

![Figure 3. Preprocessing of image 21. Top: RGB input, raw green channel, green + CLAHE, and both after z-score normalisation inside the FOV. Middle: zoom on a region with small vessels and its mask, and the distribution of normalised intensities inside the FOV. Bottom: augmented 48 × 48 training patches (CLAHE input) with the manual mask outline in green](../figures/fig0c_preprocessing.png)

## 5.2 Models and training

**Models.** Both networks have three down-sampling steps, channel widths 16–32–64–128 and batch normalisation. The U-Net uses two 3 × 3 convolutions per block (482k parameters). In the residual U-Net each block has a shortcut connection around the two convolutions (505k parameters).

**Training and prediction.** Adam optimiser with a one-cycle learning rate (maximum 2e-3), batch size 64, loss = binary cross-entropy + soft Dice. A test image is predicted with overlapping 48 × 48 patches (stride 16), the overlapping probabilities are averaged, and the result is thresholded at 0.5.

**Evaluation.** Dice, sensitivity and precision are computed for each test image inside the FOV only, and averaged. Differences between configurations are tested with paired Wilcoxon signed-rank tests on the 20 per-image Dice scores.

**Vessel width.** To study thin vessels, we skeletonised each ground-truth mask and measured the local width as 2 × distance transform − 1 along the skeleton. Each vessel pixel gets the width of its nearest skeleton point. Vessels are grouped as thin (1–2 px), medium (3–4 px) and thick (5 px or more).

## 5.3 Baseline CNN

**Choice of baseline.** The baseline is the plain **U-Net** (convolutional encoder-decoder with skip connections, Section 5.2) on the **raw** green channel, trained from scratch with random initialisation. It is the simplest model in the study; the residual U-Net and CLAHE input are compared against it.

**Sanity trial.** Before the full training we ran a small trial (`python3 src/baseline.py sanity`, output in `results/baseline/sanity_check.txt`):

| Check | Result |
|---|---|
| Input batch | 64 × 1 × 48 × 48, float32 (one normalised green channel) |
| Labels | 64 × 1 × 48 × 48, values {0, 1} only |
| Output | 64 × 1 × 48 × 48 logits, same size as the label |
| Loss of the untrained model | 1.53 = BCE 0.75 (close to ln 2 = 0.69) + soft Dice 0.78 |
| Loss for a perfect / inverted prediction | 0.00 / 21.0 |
| Overfitting one batch of 64 patches (150 steps) | loss 1.53 → 0.39, Dice 0.987, so the model and loss can learn |
| Full-image prediction | 584 × 565 probability map in [0, 1]; mask = probability > 0.5 |

*Table 8. Sanity trial of the baseline.*

**Training with validation monitoring.** The baseline was then trained in each of the 5 folds on the 13 training images, with the 3 validation images of Section 4 (`python3 src/baseline.py train --fold k`). After every epoch we record the loss and Dice on a fixed set of 1,280 training patches and 1,280 validation patches, and the full-image Dice on the validation images. The **predefined selection metric** is the mean full-image Dice on the validation images at threshold 0.5; after every epoch the model is saved if this metric improved, so the stored checkpoint is the best epoch (`results/baseline/checkpoints/unet_raw_fold<k>_best.pt`). The test images are evaluated only once, with this best checkpoint.

| Setting | Value |
|---|---|
| Model | U-Net, 3 down-sampling steps, channels 16-32-64-128, BatchNorm, 482,449 parameters |
| Input | 48 × 48 patches of the raw green channel, z-score in the FOV |
| Optimizer | Adam (β = 0.9, 0.999), no weight decay |
| Learning rate | one-cycle schedule, maximum 2 × 10⁻³ |
| Batch size | 64 |
| Epochs | 8 epochs × 6,400 new random patches (100 steps per epoch) |
| Loss | binary cross-entropy + soft Dice |
| Random seeds | fold split: 0; validation split: 1000 + fold; model and patch sampling: 0 + fold |
| Selection metric | mean full-image validation Dice (threshold 0.5) |
| Stopping rule | fixed budget of 8 epochs (the one-cycle schedule ends there); the checkpoint with the best validation Dice is kept (early stopping by checkpoint selection) |

*Table 9. Baseline hyperparameters (also stored in `results/baseline/config.json` and in every checkpoint).*

![Figure 4. Training and validation curves of the baseline U-Net. Thin lines: individual folds; thick lines: mean of 5 folds. Dots: epoch of the saved best checkpoint (highest full-image validation Dice)](../figures/fig0d_baseline_curves.png)

**Curves.** Training and validation loss fall together in the first three epochs and flatten after epoch 5 as the learning rate decays. The gap between training and validation stays small (final loss 0.42 vs 0.46 on average), so the small network does not overfit within this budget. The validation Dice stops improving after epoch 6; the best checkpoint was at epoch 6–8 (mean 7.2). One fold (fold 2, validation images 21, 23, 34) has a clearly higher validation loss, which reflects harder validation images rather than overfitting, since its training loss is as low as in the other folds.

| Fold | Best epoch | Validation Dice (best) | Test Dice | Test sensitivity | Test precision |
|---|---|---|---|---|---|
| 1 | 6 | 0.7836 | 0.8079 | 0.8522 | 0.7691 |
| 2 | 7 | 0.7272 | 0.8246 | 0.8019 | 0.8502 |
| 3 | 7 | 0.7977 | 0.7384 | 0.7382 | 0.7652 |
| 4 | 8 | 0.8136 | 0.8049 | 0.7558 | 0.8659 |
| 5 | 8 | 0.8101 | 0.7720 | 0.8307 | 0.7331 |
| **Mean ± std** | 7.2 | 0.7864 ± 0.0314 | **0.7896 ± 0.0307** | 0.7958 ± 0.0432 | 0.7967 ± 0.0518 |

*Table 10. Baseline results with the best validation checkpoint (`results/baseline/baseline_summary.csv`).*

The baseline reference result is a test **Dice of 0.790 ± 0.031**, which agrees with the U-Net / raw result of the main experiment (0.789, Section 6.1).

## 5.4 Pretrained encoders

**Is transfer learning suitable here?** Arguments for it: DRIVE has only 20 labelled images, and the early layers of an ImageNet CNN detect generic edges, lines and local contrast, which are also what thin dark vessels consist of. Arguments against it: ImageNet contains natural RGB photographs of objects, while our input is one green channel of a fundus image and the targets are thin structures only 1–8 px wide; the deep, object-level ImageNet features are therefore not expected to transfer well, and a 0.5 M-parameter U-Net can already be trained from scratch on many thousands of patches. Because both views are plausible, we tested transfer learning experimentally instead of assuming it helps.

To test whether ImageNet pre-training helps, we compared three pretrained CNN encoders inside one common segmentation framework: a **U-Net decoder from the `segmentation_models_pytorch` library**, with the encoders and weights from `timm` (`src/pretrained.py`).

| Encoder | ImageNet weights (timm) | Parameters (whole U-Net) |
|---|---|---|
| ResNet-18 | `resnet18.a1_in1k` | 3.57 M |
| MobileNetV2 (width 1.0) | `mobilenetv2_100.ra_in1k` | 2.27 M |
| EfficientNet-B0 | `efficientnet_b0.ra_in1k` | 4.08 M |

*Table 11. Pretrained encoders. These three were chosen because they are light enough for CPU training; larger options such as ResNet-50, DenseNet-121 or VGG-16 were not used for this reason.*

* **What is pretrained:** only the **encoder** is initialised with ImageNet classification weights (all encoder weights were loaded; this is checked in the code). The decoder and the segmentation head are randomly initialised. The whole network is fine-tuned; no layer is frozen.
* **Framework:** U-Net decoder with 4 levels (decoder channels 128-64-32-16); the encoders are cut after 4 down-sampling steps so that the 48 × 48 patches fit (Section 5.1).
* **Input:** the normalised green channel replicated to 3 channels (Section 5.1).
* **Same protocol as the baseline:** the same folds and validation images (Section 4), the same patches, loss, optimizer, learning-rate schedule, batch size and 8-epoch budget (Table 9), the same selection metric (full-image validation Dice) and best-checkpoint saving, and the same test metrics. Only the network changes.
* **Compute budget:** 15 training runs (3 encoders × 5 folds) on a 4-core CPU, 4 runs in parallel with one thread each; about 13–15 minutes per run and about 70 minutes in total. The ImageNet weight files had to be downloaded from the timm GitHub releases because the Hugging Face hub was not reachable from the training machine.

## 5.5 Transfer learning in two stages and controlled improvements

**Checkpoint source and pretraining data.** All three encoders use ImageNet-1k classification weights from the `timm` library, downloaded from its official GitHub releases: `resnet18_a1_0-d63eafa0.pth`, `mobilenetv2_100_ra-b33bc2c4.pth` and `efficientnet_b0_ra-3dd342df.pth`. ImageNet consists of natural photographs collected from the web; it contains no retinal fundus images and no DRIVE images, so none of our validation or test images were seen during pre-training.

**Two-stage transfer learning.** For each encoder we trained the same U-Net as in Section 5.4 in two stages, with the same 8-epoch budget as before (`python3 src/experiments.py tl`):

| Stage | Epochs | Trained layers | Frozen layers | Learning rate (one-cycle max) |
|---|---|---|---|---|
| 1. Frozen encoder | 1–4 | decoder + segmentation head | whole encoder | 2 × 10⁻³ |
| 2. Fine-tuning | 5–8 | decoder + head + the two deepest encoder levels (ResNet-18: `layer2`, `layer3`; MobileNetV2 and EfficientNet-B0: `blocks.2`–`blocks.4`) | stem and early blocks (ResNet-18: `conv1`, `layer1`; others: `conv_stem`, `blocks.0`–`blocks.1`) | 2 × 10⁻⁴ (10× smaller) |

*Table 14. Layers trained in each stage.*

| Encoder | Trainable parameters, stage 1 | Trainable parameters, stage 2 | Total |
|---|---|---|---|
| ResNet-18 | 0.79 M | 3.42 M | 3.57 M |
| MobileNetV2 | 0.46 M | 0.99 M | 2.27 M |
| EfficientNet-B0 | 0.49 M | 1.32 M | 4.08 M |

*Table 15. Trainable parameters per stage.*

**Normalisation layers.** Frozen encoder parts are not only excluded from the optimizer: their BatchNorm layers are also kept in **evaluation mode**, so their running mean and variance stay at the ImageNet values and are not changed by our small batches of vessel patches. When a block is unfrozen in stage 2, its BatchNorm layers switch to training mode and are updated together with the weights. The decoder BatchNorm layers are always trained.

**Input differences.** As in Section 5.4, the pretrained models receive the normalised green channel replicated to 3 channels, the scratch models a single channel; patch size (48 × 48), sampling and augmentation are the same for all models.

**One-factor-at-a-time improvements.** On the baseline U-Net (from scratch, raw input) we changed exactly one factor at a time and kept everything else as in Table 9 (`python3 src/experiments.py imp`):

| Variant | Single change compared with the baseline |
|---|---|
| Extra augmentation | in addition to flips and rotations, random intensity changes on training patches: contrast × 0.8–1.2, brightness ± 0.2, a mild non-linear (gamma-like) curve and Gaussian noise (σ = 0.05) |
| Class weighting | the BCE term weights vessel pixels 3× (`pos_weight = 3`); soft Dice term unchanged |
| Tversky loss | BCE + Tversky loss (α = 0.3 for false positives, β = 0.7 for false negatives) instead of BCE + soft Dice, to penalise missed vessels, which are mostly thin, more strongly |

*Table 16. Improvement variants.*

All runs use the same folds, validation images, test images, metrics, selection metric and best-checkpoint rule as the baseline. In addition we report the sensitivity for thin vessels (1–2 px, Section 5.2) on the test images, because thin vessels are the main weakness found in Section 6.3. In total these experiments needed 30 training runs (about 1.5–2 hours on the 4-core CPU).

# 6. Results

## 6.1 Overall accuracy

| Configuration | Dice | Sensitivity | Precision |
|---|---|---|---|
| U-Net / raw | 0.7885 ± 0.0325 | 0.7958 ± 0.0497 | 0.7952 ± 0.0602 |
| U-Net / CLAHE | 0.7913 ± 0.0304 | 0.7978 ± 0.0437 | 0.7968 ± 0.0553 |
| Res U-Net / raw | 0.7878 ± 0.0314 | 0.7960 ± 0.0483 | 0.7951 ± 0.0606 |
| Res U-Net / CLAHE | 0.7890 ± 0.0318 | 0.7980 ± 0.0449 | 0.7934 ± 0.0604 |

*Mean ± standard deviation over the 5 folds, inside the FOV.*

The four configurations perform almost identically. The variation between folds (about 0.03 Dice) is much larger than the differences between configurations, so none of them can be called clearly better. Fold 2 (images 21, 30, 34, 40) was the hardest for all models, with a Dice of about 0.74–0.75.

**Residual vs. plain U-Net.** The residual U-Net was not better. Its per-image Dice was lower by 0.0006 (raw) and 0.0023 (CLAHE). The second difference has p = 0.040 but is not significant after correcting for the four comparisons made (p < 0.0125 needed). The networks are shallow, so residual connections probably have little to add here.

**Effect of CLAHE.** CLAHE increased Dice by 0.0028 for the U-Net and 0.0011 for the residual U-Net (p = 0.43 and 0.35, not significant). The pooled AUC increased a little more clearly (U-Net 0.9607 → 0.9665, residual U-Net 0.9632 → 0.9657). Normalising the image inside the FOV already removes much of the uneven illumination, which may be why CLAHE adds little.

## 6.2 Thin vessels

| Configuration | Thin (1–2 px) | Medium (3–4 px) | Thick (≥ 5 px) |
|---|---|---|---|
| U-Net / raw | 0.6317 | 0.8481 | 0.8655 |
| U-Net / CLAHE | 0.6363 | 0.8502 | 0.8657 |
| Res U-Net / raw | 0.6301 | 0.8497 | 0.8659 |
| Res U-Net / CLAHE | 0.6347 | 0.8514 | 0.8661 |

*Sensitivity by vessel width, pooled over all test images.*

CLAHE raises thin-vessel sensitivity by about 0.005 for both models. This is the largest gain of any width class, but it is small. Thin vessels are 30% of all vessel pixels but 52–53% of the missed vessel pixels in every configuration.

![Figure 5. Sensitivity by vessel width](../figures/fig2_width_sensitivity.png)

## 6.3 Missed narrow vessels

![Figure 6. Example results. White: correctly detected, red: missed vessel, blue: false positive](../figures/fig3_qualitative.png)

![Figure 7. Zoom on a region with thin vessels, for all four models](../figures/fig4_zoom_thin_vessels.png)

In the error maps, the missed vessels are mostly faint, low-contrast branches in the periphery. In the zoomed example, all four models miss the same thin branches. Some thin vessels are found only partly or are shifted by one pixel; because many vessels are only 1–2 px wide, such a shift counts as both a miss and a false positive, so part of the low thin-vessel sensitivity comes from the annotation boundary and not only from missed detection. Thick vessels are often slightly over-segmented.

Probable reasons for the missed thin vessels are their very low contrast, the loss of resolution caused by pooling in the encoder, the strong class imbalance, and the subjectivity of the faintest annotations. We did not test these explanations separately.

## 6.4 Settings selected on the validation set

To follow the training / validation / test protocol of Section 4, every configuration was trained again on 13 images per fold, with the number of epochs and the threshold chosen on the 3 validation images (20 additional training runs, `src/validate.py`). The test images were evaluated once with the selected settings. For comparison, the same models were also evaluated with the fixed settings (8 epochs, threshold 0.5).

| Configuration | Selected epochs (mean, range) | Selected threshold (mean, range) | Test Dice, selected settings | Test Dice, fixed settings |
|---|---|---|---|---|
| U-Net / raw | 7.4 (6–8) | 0.47 (0.35–0.55) | 0.7893 ± 0.0311 | 0.7891 ± 0.0301 |
| U-Net / CLAHE | 7.2 (6–8) | 0.49 (0.40–0.55) | 0.7894 ± 0.0272 | 0.7907 ± 0.0281 |
| Res U-Net / raw | 7.8 (7–8) | 0.48 (0.35–0.60) | 0.7877 ± 0.0293 | 0.7882 ± 0.0290 |
| Res U-Net / CLAHE | 8.0 (8–8) | 0.49 (0.40–0.60) | 0.7885 ± 0.0301 | 0.7888 ± 0.0293 |

*Table 6. Nested validation: mean ± standard deviation over the 5 test folds. Per-fold choices are in `results/validation_selection.csv`.*

The validation set mostly selected the last or nearly the last epoch and a threshold close to 0.5. With these selected settings the test Dice (0.788–0.789) is practically the same as with the fixed settings (0.788–0.791) and as in the main experiment (Table in 6.1, 0.788–0.791); the differences are below 0.002 Dice, much smaller than the variation between folds. This confirms that the fixed settings used in the main experiment were reasonable and that the reported test results are not inflated by choosing settings on the test images. The conclusions of Sections 6.1–6.3 do not change.

## 6.5 Pretrained encoders vs. the baseline

| Model | Pretrained | Parameters | Best epoch (mean) | Validation Dice | Test Dice | Test sensitivity | Test precision |
|---|---|---|---|---|---|---|---|
| U-Net from scratch (baseline) | no | 0.48 M | 7.2 | 0.7864 | 0.7896 ± 0.0307 | 0.7958 | 0.7967 |
| U-Net + ResNet-18 | encoder | 3.57 M | 7.2 | 0.7930 | 0.7925 ± 0.0260 | 0.7937 | 0.8041 |
| U-Net + MobileNetV2 | encoder | 2.27 M | 6.4 | 0.7931 | 0.7882 ± 0.0248 | 0.7910 | 0.8011 |
| U-Net + EfficientNet-B0 | encoder | 4.08 M | 7.8 | **0.7964** | **0.7928 ± 0.0260** | 0.7973 | 0.8019 |

*Table 12. Pretrained encoders compared with the baseline, all with the best validation checkpoint; mean ± standard deviation over the 5 test folds (`results/pretrained/comparison.csv`).*

| Comparison (per-image test Dice, n = 20) | Mean difference | Images improved | Wilcoxon p |
|---|---|---|---|
| ResNet-18 − baseline | +0.0030 | 15 / 20 | 0.261 |
| MobileNetV2 − baseline | −0.0014 | 7 / 20 | 0.245 |
| EfficientNet-B0 − baseline | +0.0032 | 17 / 20 | 0.030* |

*Table 13. Paired comparison with the baseline. \*Not significant after Bonferroni correction for three comparisons (threshold 0.017).*

![Figure 8. Mean full-image validation Dice per epoch for the baseline and the three pretrained encoders](../figures/fig6_pretrained_val_curves.png)

**Interpretation.** Pre-training mainly speeds up learning: after the first epoch the pretrained models already reach a validation Dice of about 0.73–0.74, compared with 0.66 for the baseline, and they stay ahead during training. At the end of the 8-epoch budget the difference is small. ResNet-18 and EfficientNet-B0 improve the test Dice by about 0.003 and are slightly more stable across folds (std 0.026 vs. 0.031); EfficientNet-B0 is better on 17 of 20 images, but the gain is not significant after correction. MobileNetV2 is on the level of the baseline. The pretrained models also need 5–8 times more parameters. A likely reason for the small gain is the domain gap: ImageNet features are learned from natural RGB photographs, whereas our input is a single green channel of a fundus image where the target structures are thin lines a few pixels wide, so most of what the model needs is learned during fine-tuning anyway.

## 6.6 Transfer-learning stages and controlled improvements

**Frozen encoder vs. fine-tuning.**

| Encoder | Val Dice, best in stage 1 (frozen) | Val Dice, best in stage 2 (later blocks fine-tuned) | Val Dice, full fine-tuning (Section 6.5) | Test Dice, two-stage | Test Dice, full fine-tuning |
|---|---|---|---|---|---|
| ResNet-18 | 0.7856 | 0.7893 | **0.7930** | 0.7879 ± 0.0260 | 0.7925 ± 0.0260 |
| MobileNetV2 | 0.7831 | 0.7850 | **0.7931** | 0.7841 ± 0.0293 | 0.7882 ± 0.0248 |
| EfficientNet-B0 | 0.7752 | 0.7776 | **0.7964** | 0.7828 ± 0.0231 | 0.7928 ± 0.0260 |

*Table 17. Validation Dice is the mean over the 5 folds of the best epoch within each stage; test Dice uses the best checkpoint over all 8 epochs (`results/experiments/summary.csv`).*

With a frozen ImageNet encoder, training only the decoder already gives a validation Dice of 0.775–0.786, close to the baseline trained from scratch (0.786). Unfreezing the two deepest encoder levels with a 10× smaller learning rate improves the validation Dice in every encoder, but only slightly (+0.002 to +0.004), and in 12 of 15 runs the best checkpoint came from stage 2. Fine-tuning the whole network from the start with the normal learning rate (Section 6.5) is better than the two-stage schedule for all three encoders, by 0.004–0.019 validation Dice. With an equal budget of 8 epochs, spending half of it with a frozen encoder leaves too little time to adapt the ImageNet features to thin vessels in a single green channel, which are far from natural images.

**One-factor-at-a-time improvements (baseline U-Net from scratch).**

| Variant | Val Dice | Test Dice | Test sensitivity | Test precision | Thin-vessel sensitivity (1–2 px) |
|---|---|---|---|---|---|
| Baseline (BCE + soft Dice) | **0.7864** | **0.7896 ± 0.0307** | 0.7958 | 0.7967 | 0.627 |
| + extra intensity augmentation | 0.7855 | 0.7860 ± 0.0311 | 0.8079 | 0.7821 | 0.647 |
| + class weighting (pos_weight 3) | 0.7798 | 0.7808 ± 0.0345 | **0.8452** | 0.7380 | **0.694** |
| BCE + Tversky loss (0.3 / 0.7) | 0.7840 | 0.7825 ± 0.0324 | 0.8271 | 0.7548 | 0.678 |

*Table 18. One factor changed at a time; everything else as in Table 9.*

None of the three changes increased the validation Dice. Class weighting and the Tversky loss do what they are designed for: they make the model find more vessels, especially thin ones (thin-vessel sensitivity 0.627 → 0.694 with class weighting and 0.678 with Tversky), but they also produce more false positives, so precision drops more than sensitivity rises and Dice falls slightly. Extra intensity augmentation has almost no effect on Dice (−0.001 on validation) and a small positive effect on sensitivity. These variants are therefore useful if missing thin vessels is more costly than false alarms, but they do not improve the main metric.

**Final model selection (validation only).** We choose the final models by validation Dice, without assuming that transfer learning must win:

| Rank | Model | Val Dice | Test Dice |
|---|---|---|---|
| 1 | U-Net + EfficientNet-B0, full fine-tuning | **0.7964** | 0.7928 ± 0.0260 |
| 2 | U-Net + MobileNetV2, full fine-tuning | 0.7931 | 0.7882 ± 0.0248 |
| 3 | U-Net + ResNet-18, full fine-tuning | 0.7930 | 0.7925 ± 0.0260 |
| – | Best model from scratch: baseline U-Net | 0.7864 | 0.7896 ± 0.0307 |

*Table 19. Final selection by validation Dice. Test Dice is shown only to report the chosen models; it was not used for the selection.*

The selected final model is the **U-Net with an ImageNet-pretrained EfficientNet-B0 encoder, fully fine-tuned**. Its advantage over the best scratch model is small (+0.010 validation Dice, +0.003 test Dice, not statistically significant, Section 6.5), so the scratch U-Net, with 8 times fewer parameters, remains a strong and cheaper alternative. Among the scratch models, the original baseline configuration stays the best on validation.

## 6.7 Final evaluation on the test set and error analysis

**Procedure.** The final comparison models, their checkpoints and the threshold (0.5) were all fixed on validation data before this evaluation (Sections 6.4–6.6); nothing was changed after looking at the test results. All models are evaluated with exactly the same procedure (`python3 src/final_eval.py`): each of the 20 images is predicted by the model of the fold in which it is a test image, using its best-validation checkpoint and 48 × 48 sliding windows (stride 16). Metrics are computed per image inside the FOV and then averaged over the 20 images; the ± value is the standard deviation over the 5 folds. The task has one foreground class (vessel), so Dice and IoU are reported for the vessel class; pixels outside the FOV are excluded, and background pixels inside the FOV enter only through false positives and specificity. AUC is computed on the pooled probabilities of all test pixels inside the FOV. Inference time is the median time to predict one full 584 × 565 image on the same 4-core CPU (4 threads), with all models measured in turn after a warm-up; repeated measurements varied by about ±25%, so only large differences are meaningful.

| Model | Architecture | Pretrained weights | Training strategy | Key settings |
|---|---|---|---|---|
| U-Net (scratch) | U-Net, 3 down-sampling steps, 16–128 channels | none (random init.) | trained from scratch | 1-ch green, 8 epochs, Adam one-cycle 2e-3, BCE + soft Dice |
| U-Net + ResNet-18 | smp U-Net, 4 levels | ImageNet-1k, timm `resnet18.a1_in1k` | full fine-tuning | 3-ch replicated green, otherwise identical |
| U-Net + MobileNetV2 | smp U-Net, 4 levels | ImageNet-1k, timm `mobilenetv2_100.ra_in1k` | full fine-tuning | same |
| U-Net + EfficientNet-B0 | smp U-Net, 4 levels | ImageNet-1k, timm `efficientnet_b0.ra_in1k` | full fine-tuning | same |

*Table 20. Final comparison models (all: 48 × 48 patches, batch 64, best checkpoint by validation Dice, threshold 0.5).*

| Model | Params | Checkpoint | Inference / image | Dice | IoU | Sensitivity | Precision | Specificity | AUC |
|---|---|---|---|---|---|---|---|---|---|
| U-Net (scratch) | 0.48 M | 1.9 MB | 1.5 s | 0.7896 ± 0.0307 | 0.6573 ± 0.0366 | 0.7958 | 0.7967 | 0.9709 | 0.9588 |
| U-Net + ResNet-18 | 3.57 M | 13.7 MB | 2.4 s | 0.7925 ± 0.0260 | 0.6603 ± 0.0319 | 0.7937 | **0.8041** | **0.9721** | 0.9630 |
| U-Net + MobileNetV2 | 2.27 M | 8.9 MB | 2.4 s | 0.7882 ± 0.0248 | 0.6546 ± 0.0293 | 0.7910 | 0.8011 | 0.9715 | 0.9589 |
| U-Net + EfficientNet-B0 | 4.08 M | 15.9 MB | 2.0 s | **0.7928 ± 0.0260** | **0.6606 ± 0.0320** | **0.7973** | 0.8019 | 0.9714 | **0.9631** |

*Table 21. Test results of the final models (`results/final/final_comparison.csv`, per image in `results/final/per_image_metrics.csv`).*

| Model | Thin (1–2 px) | Medium (3–4 px) | Thick (≥ 5 px) | Missed vessel pixels that are thin | False positives within 2 px of a vessel |
|---|---|---|---|---|---|
| U-Net (scratch) | 0.627 | 0.848 | 0.869 | 53% | 80% |
| U-Net + ResNet-18 | 0.625 | 0.847 | 0.867 | 53% | 82% |
| U-Net + MobileNetV2 | 0.624 | 0.845 | 0.861 | 52% | 81% |
| U-Net + EfficientNet-B0 | 0.637 | 0.852 | 0.865 | 52% | 81% |

*Table 22. Sensitivity by vessel width and location of the errors on the test set.*

**Findings.**

* **The four models are almost equal.** The selected final model, U-Net + EfficientNet-B0, has the highest test Dice (0.793) and IoU (0.661), but its lead over the 8× smaller scratch U-Net is only +0.003 Dice; ResNet-18 is just as good, and MobileNetV2 is slightly *worse* than the scratch model. The paired comparison with the scratch U-Net is not significant after correction for any encoder (Table 13).
* **The small gain of the pretrained models comes mostly from one image.** On image 34, EfficientNet-B0 and ResNet-18 reach a Dice of 0.59 vs. 0.54 for the scratch U-Net; on the other 19 images the mean difference is below 0.001 (Figure 9). The more complex models therefore do not perform better on typical images.
* **Cost.** The pretrained models are 5–8.5 times larger and took 1.3–1.6 times longer per image on our CPU. For this task the scratch U-Net gives practically the same accuracy at a much lower cost.

![Figure 9. Per-image test Dice of the four final models; images sorted by the scratch U-Net Dice](../figures/fig9_final_per_image_dice.png)

![Figure 10. Representative test images: best, median and worst image for the final model, with the error maps of the scratch U-Net and the EfficientNet-B0 model. White: correct vessel, red: missed vessel, blue: false positive](../figures/fig7_final_success_failure.png)

**Successes.** On typical images (e.g. image 35, Dice 0.84, and image 38, Dice 0.81) all large and medium vessels are found with correct topology, and most remaining errors are one-pixel shifts along the vessel borders (thin red/blue edges in Figure 10). Seventeen of the 20 images have a Dice between 0.78 and 0.84 for all models.

**Failures.** Two images are clearly harder for every model: **image 34** (Dice 0.54–0.59) shows a large bright atrophic area around the optic disc, and **image 23** (Dice 0.64–0.65) has low contrast and uneven, hazy illumination. These are properties of the images, not of one model: all four models fail on the same images (Figure 9).

![Figure 11. Zoom on three typical difficult regions. Top: bright atrophic area in image 34, where wide vessels with unusual contrast are missed. Middle: optic disc of image 38 with false positives at the disc boundary and between vessels. Bottom: thin vessels near the macula in image 38](../figures/fig8_final_difficult_regions.png)

**Difficult regions and boundaries (Figure 11).**

1. **Unusual background.** In the bright atrophic area of image 34 even wide vessels are missed (large red areas), because their contrast against the very bright, textured background is different from anything in the training patches. The pretrained encoders miss slightly less here, which explains most of their advantage.
2. **Optic disc.** At the optic disc, where many vessels meet on a bright background, all models produce false positives between and around vessels (blue areas).
3. **Thin vessels.** Thin vessels (1–2 px) are detected with a sensitivity of only 0.62–0.64 compared with 0.85–0.87 for wider vessels, and they make up 52–53% of all missed vessel pixels although they are only 30% of the vessel pixels. Many of them are faint, low-contrast branches near the macula and in the periphery.
4. **Vessel borders.** About 80% of all false-positive pixels lie within 2 px of a reference vessel, i.e. they are border errors (vessels drawn slightly too wide or shifted) rather than false detections in the background. For 1–2 px vessels, a one-pixel shift counts as both a miss and a false positive, which partly reflects the uncertainty of the manual annotation at vessel borders.

# 7. Demonstration and Reproducibility

**Demo.** `src/demo.py` loads a saved model and segments the vessels of an unseen fundus image: it applies the training preprocessing, predicts the vessel probability with 48 × 48 sliding windows, thresholds it at 0.5 and draws the predicted mask over the image. By default it uses the final model (U-Net + EfficientNet-B0, `models/final_efficientnet_b0.pt`); `--model unet` uses the small scratch U-Net. Figure 12 shows the result on image 01 of the **official DRIVE test set**, which was never used in any part of development. If no FOV mask is given, the field of view is estimated from the image, and images of another size are resized to the DRIVE resolution, with the mask resized back by nearest-neighbour interpolation.

![Figure 12. Demo on an unseen image (official DRIVE test image 01): input, predicted vessel probability and predicted mask (green) over the image, U-Net + EfficientNet-B0](../figures/fig10_demo_unseen_test01.png)

**Can another person run it?** We tested the instructions of the README from a clean setup: a fresh clone of the repository, a new Python virtual environment and `pip install -r requirements.txt` (about 2 minutes). The demo then ran without changes on unseen test images and on an image of a different size, and the training sanity check (`src/baseline.py sanity`) reproduced exactly the same numbers as in Table 8.

**Submission checklist.**

| Item | Where |
|---|---|
| Source code, dependencies, install and run instructions | `src/`, `requirements.txt` (exact versions in `requirements-lock.txt`), `README.md` |
| Dataset source, subset, preprocessing, partitions | Sections 3–5.1; `results/folds.json`; inner validation split in `src/validate.py` |
| Saved final model weights | `models/final_efficientnet_b0.pt`, `models/unet_scratch.pt`; scratch U-Net 5-fold checkpoints in `results/baseline/checkpoints/`; 5-fold checkpoints of the pretrained models in the GitHub release `v1.0-checkpoints` |
| Sources of pretrained weights | timm ImageNet-1k weights, links in README Section 3 and Section 5.5 |
| Report: objective, dataset, CNN architectures, transfer-learning suitability, frozen / fine-tuning experiments, results, error analysis, limitations, conclusion | Sections 1, 3, 5.2–5.5, 6, 8, 9 |
| Training curves, comparison table, prediction examples | Figures 4 and 8 (curves), Tables 12, 20–21 (comparison), Figures 6, 7 and 10–12 (predictions) |
| Presentation slides, working demo, individual contribution table | `slides/`, `src/demo.py`, Table 2 |
| Acknowledgements | Section 10 |
| Test set kept separate | test folds used only for the final evaluation (Section 4); the official DRIVE test images only in the demo |
| Experiment records | `results/`: partitions, per-epoch histories, training logs, per-image metrics, summary tables |

*Table 23. Final submission checklist.*

# 8. Limitations

* Only 20 images are available (4 per fold), so differences below about 0.01 Dice cannot be resolved.
* We used one random outer split, one random inner validation split and one random seed per fold.
* The networks are small (about 0.5M parameters for the scratch models, 2–4M for the pretrained ones) and were trained for a short time on a CPU, so the comparison between models applies to this training budget. Larger pretrained encoders (e.g. ResNet-50) were not tested.
* The main experiment used a fixed threshold of 0.5 and 8 epochs. Selecting them on a validation split (Section 6.4) gave the same results, but other hyperparameters (learning rate, patch size, network width) were not tuned.
* Only one annotator is available, and the thinnest vessels are the most subjective.
* A pixel-wise sensitivity is strict for 1–2 px vessels; a tolerance-based metric would be fairer.

# 9. Conclusion

With image-level cross-validation on DRIVE, the patch-based U-Net reaches a Dice of about 0.79. The residual U-Net and CLAHE preprocessing did not change this in a meaningful way; CLAHE gave only a small gain in AUC and in thin-vessel sensitivity. ImageNet-pretrained encoders (ResNet-18, MobileNetV2, EfficientNet-B0) learn faster than the scratch baseline but improve the final test Dice only slightly (at most +0.003, 0.793 vs. 0.790), which is not statistically significant. Freezing the encoder first and fine-tuning only its later blocks was worse than full fine-tuning within the same 8-epoch budget, and class weighting or a Tversky loss raised thin-vessel sensitivity (up to 0.69 from 0.63) at the cost of precision and Dice. Selected on validation Dice, the final model is the U-Net with a fully fine-tuned EfficientNet-B0 encoder, with the scratch U-Net as a nearly equal, much smaller alternative. On the held-out test images the final model reaches a Dice of 0.793 and an IoU of 0.661; its small advantage over the scratch U-Net (Dice 0.790, IoU 0.657) comes almost entirely from one difficult image, while it is 8.5 times larger and about 1.3 times slower, so in practice the scratch U-Net is the better trade-off. Narrow vessels remain the main weakness of all models: they are under a third of the vessel pixels but over half of the missed ones.

# 10. Acknowledgements and References

**Dataset.** DRIVE: J. Staal, M. D. Abràmoff, M. Niemeijer, M. A. Viergever, B. van Ginneken, "Ridge-based vessel segmentation in color images of the retina", *IEEE Transactions on Medical Imaging* 23(4), 501–509, 2004. <https://drive.grand-challenge.org/>

**Pretrained models.** ImageNet-1k weights from PyTorch Image Models (timm), R. Wightman, <https://github.com/huggingface/pytorch-image-models>, for ResNet-18 (K. He et al., "Deep residual learning for image recognition", CVPR 2016), MobileNetV2 (M. Sandler et al., CVPR 2018) and EfficientNet-B0 (M. Tan, Q. Le, ICML 2019). ImageNet: J. Deng et al., CVPR 2009.

**Reused code and libraries.** The U-Net decoder with pretrained encoders comes from segmentation_models_pytorch (P. Iakubovskii, <https://github.com/qubvel-org/segmentation_models.pytorch>). We also used PyTorch, OpenCV (CLAHE), scikit-image (skeletonisation), SciPy, scikit-learn, NumPy, pandas and Matplotlib. The U-Net architecture follows O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional networks for biomedical image segmentation", MICCAI 2015. All other code in the repository was written for this project.
