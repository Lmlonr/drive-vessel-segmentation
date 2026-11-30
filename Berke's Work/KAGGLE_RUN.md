# Retinal vessel segmentation on Kaggle

Open the [project notebook](https://www.kaggle.com/code/blackmons5/drive-retinal-vessel-segmentation/edit) in the project owner's Kaggle account. Its private **DRIVE Course Experiment Inputs** dataset contains the 20 labelled training images, 20 official test images, training annotations, FOV masks, fold assignments, experiment script and the three TorchVision ImageNet-1K V1 encoder checkpoints. Internet access is optional once the input is attached.

## Run the experiment

1. Select the Kaggle GPU accelerator and run the notebook cell. The training script uses one GPU.
2. The experiment trains four CNNs across five outer folds. Each fold has 12 training, four inner-validation and four held-out images. The checkpoint with the highest inner-validation Dice is used for outer evaluation. The run prints `DRIVE_RUN_COMPLETE` after all 20 fits and test-image predictions finish.
3. In Kaggle Output, open `drive_results` for the per-image metrics, training curves, best checkpoint and split records for each fit, and 20 pairs of test masks and overlays. The notebook also builds `drive_report_evidence.zip` with metrics, curves and images. The archive excludes the fold weights to keep the evidence download small.

The training entry point is `src/kaggle_transfer.py`. It uses Python, PyTorch, TorchVision, NumPy, pandas, Pillow and matplotlib. The execution environment and dependency versions are recorded in the run outputs when available. To rerun with new settings use a new output folder. Within an unchanged run, the script resumes folds with a completed results record.

## Run the saved model on the test images

In a Kaggle Python cell with the project input and original training output available, run the following. The checkpoint path and architecture are read from the completed run record.

```python
from pathlib import Path
import json
import subprocess
import sys

script = next(Path("/kaggle/input").rglob("kaggle_transfer.py"))
results = Path("/kaggle/working/drive_results")
run = json.loads((results / "run_summary.json").read_text())
subprocess.run(
    [sys.executable, str(script), "--root", str(script.parent),
     "--model", run["demo_model"],
     "--predict-with", str(results / run["checkpoint"]),
     "--out", "/kaggle/working/demo_replay"],
    check=True,
)
```

Each image produces a binary vessel mask and a green overlay on the original photograph. Test FOV masks delimit the retina. The official test subset supplied here has no reference vessel annotations, so the reported Dice and IoU values come from held-out labelled training images.

## Compare Keras with PyTorch

Run the Keras cells after the PyTorch experiment in the same notebook. They build native TensorFlow/Keras networks with the same initial weights, crop order, image partitions and training budget. The reference outputs must contain the 20 PyTorch checkpoints. The Keras script tests initial prediction agreement and checks the reference checkpoints against their recorded held-out Dice before training. It scores pixel accuracy, foreground Dice and foreground IoU inside each image's FOV.

The notebook writes `keras_results/per_image.csv`, `comparison.csv`, `training_curves.csv`, training logs, per-fold records and `best.weights.h5` checkpoints. The portable `drive_keras_results.zip` includes a validation-selected checkpoint, the script and numeric evidence. In the local project, the corresponding extracts are in `results/kaggle_transfer` and `results/keras_transfer`.

## Earlier patch study

The patch-based U-Net and residual U-Net study is a separate experiment. Its original scripts expect the labelled image tree at `data/training` relative to the project folder. With that layout, run `python src/vrs.py run --epochs 8 --patches 6400` followed by `python src/analyze.py` in a Kaggle workspace containing those scripts. This study also uses OpenCV, SciPy, scikit-image and scikit-learn. Its published scores, per-image data and error figures are already present locally. Its original per-fold probability archives are not included.
