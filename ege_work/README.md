# Extension: reproduction and tolerance-aware evaluation

Supplement to the main report (`report/report.md`). It addresses two items of the main report's Limitations (Section 8):

* **One random seed per fold.** The full main experiment (`src/vrs.py`, 20 models) was re-run on a different machine and operating system with identical code, seeds, folds and PyTorch version.
* **A tolerance-based metric would be fairer for thin vessels.** The out-of-fold predictions were evaluated with a 1-pixel tolerance, a centreline-based sensitivity and clDice.

The full write-up is in `extension_reproduction_and_tolerance.docx`.

## Key results

| | Result |
|---|---|
| Reproduction | Mean Dice per configuration changed by ≤ 0.0003, fold-level Dice by ≤ 0.0022 |
| Paired test that changed | Res U-Net − U-Net (raw): p = 0.114 → **0.0107** (below the Bonferroni threshold 0.0125) |
| Thin-vessel sensitivity | 0.63 strict → 0.77 with 1-px tolerance (medium/thick: 0.97) |
| Thin vessels missed entirely | ~28% of thin-vessel centreline pixels have no prediction within 1 px |
| False positives at vessel borders | 76–77% within 1 px, 80–82% within 2 px (agrees with Table 22 of the main report) |
| clDice | 0.797–0.802; same ranking as Dice |

## Contents

| Path | Content |
|---|---|
| `extension_reproduction_and_tolerance.docx` | Report of this extension |
| `extend.py` | Analysis script (reads the main experiment's files, writes only inside `extension/`) |
| `results/train_log_rerun.txt` | Training log of the re-run |
| `results/reproduction_folds.csv` | Fold-level metrics of the original run and the re-run |
| `results/rerun_dice_per_image.csv`, `results/rerun_paired_tests.csv` | Per-image Dice and paired Wilcoxon tests of the re-run |
| `results/tolerance_metrics.csv` | Strict, 1-px tolerant and centreline sensitivity by width; precision; false-positive location |
| `results/cldice_per_image.csv`, `results/cldice_summary.csv` | Dice and clDice |
| `figures/tolerant_width_sensitivity.png` | Strict vs. tolerant sensitivity by vessel width |

## How to run

From the repository root, with the DRIVE training data in `data/training/` (main README, Section 2):

```bash
python3 src/vrs.py run --epochs 8 --patches 6400   # out-of-fold predictions (~1.5 h), if not done yet
python3 extension/extend.py
```

No new dependencies are needed beyond `requirements.txt`.
