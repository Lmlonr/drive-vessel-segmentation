"""Extension of the main experiment (src/vrs.py): reproduction check and tolerance-aware evaluation.

Addresses two items of the report's Limitations (Section 8):
  * "one random seed per fold"            -> compare the original run with an independent re-run
  * "a tolerance-based metric would be fairer" -> 1-px tolerant sensitivity / precision by vessel width,
                                                  centreline sensitivity and clDice

Inputs (nothing existing is modified):
  results/train_log.txt                    original run (fold-level metrics)
  extension/results/train_log_rerun.txt    log of the re-run (same command, other machine)
  results/<cfg>_fold<k>.npz                out-of-fold predictions written by `src/vrs.py run`
  data/training/...                        DRIVE training images (see README, Section 2)
Outputs: extension/results/*.csv and extension/figures/tolerant_width_sensitivity.png

Usage (after `python3 src/vrs.py run --epochs 8 --patches 6400`):
  python3 extension/extend.py
  python3 extension/extend.py --root /path/to/other/checkout   # read inputs from another folder
"""
import argparse, json, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))            # the extension/ folder
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.abspath(os.path.join(HERE, "..")))
ROOT = ap.parse_args().root
DATA = next((d for d in [f"{ROOT}/data/training", f"{ROOT}/training"] if os.path.isdir(d)), f"{ROOT}/data/training")
RES = f"{ROOT}/results"                                       # inputs of the main experiment (read only)
EXT, FIG = f"{HERE}/results", f"{HERE}/figures"               # outputs stay inside extension/
os.makedirs(EXT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

CFGS = ["unet_raw", "unet_clahe", "resunet_raw", "resunet_clahe"]
LABEL = {"unet_raw": "U-Net / raw", "unet_clahe": "U-Net / CLAHE",
         "resunet_raw": "Res U-Net / raw", "resunet_clahe": "Res U-Net / CLAHE"}
COLORS = {"unet_raw": "#888780", "unet_clahe": "#378ADD", "resunet_raw": "#D4537E", "resunet_clahe": "#1D9E75"}
BINS = [("thin (1-2 px)", 0, 2.5), ("medium (3-4 px)", 2.5, 4.5), ("thick (>=5 px)", 4.5, 99)]
TOL1 = np.ones((3, 3), bool)                                   # 1-px tolerance (8-neighbourhood)

if not os.path.isdir(f"{DATA}/images"):
    raise SystemExit(f"No DRIVE training images in {DATA}/images (see README, Section 2).")
missing = [f"{c}_fold{k}.npz" for c in CFGS for k in range(5) if not os.path.exists(f"{RES}/{c}_fold{k}.npz")]
if missing:
    raise SystemExit(f"Missing predictions {missing[:3]}... Run `python3 src/vrs.py run --epochs 8 --patches 6400` first.")

meta = json.load(open(f"{RES}/folds.json")); ids, folds = meta["ids"], meta["folds"]
n = len(ids); fold_of = {i: fi for fi, f in enumerate(folds) for i in f}
gt = [np.array(Image.open(f"{DATA}/1st_manual/{i}_manual1.gif")) > 0 for i in ids]
fov = [np.array(Image.open(f"{DATA}/mask/{i}_training_mask.gif")) > 0 for i in ids]

# local vessel width, same definition as src/analyze.py
widthmap = []
for g in gt:
    sk = skeletonize(g); dt = ndi.distance_transform_edt(g)
    w_sk = np.where(sk, 2 * dt - 1, 0)
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    widthmap.append(np.where(g, w_sk[iy, ix], 0))
gt_skel = [skeletonize(g) for g in gt]

probs = {}
for c in CFGS:
    P = [None] * n
    for fi in range(len(folds)):
        z = np.load(f"{RES}/{c}_fold{fi}.npz")
        for k, i in enumerate(z["test_idx"]): P[int(i)] = z["probs"][k].astype(np.float32)
    probs[c] = P


def dice(pred, g, f):
    p, t = pred[f], g[f]
    return 2 * (p & t).sum() / max(p.sum() + t.sum(), 1)


# ------------------------------------------------------------ 1. reproduction
pat = re.compile(r"\[(\w+)\] fold (\d) done \d+s\s+dice=([\d.]+) sens=([\d.]+) prec=([\d.]+)")
def read_runs(path):
    runs, cur = [], []
    if not os.path.exists(path): return runs
    for line in open(path, encoding="utf-8"):
        m = pat.search(line)
        if m: cur.append(dict(cfg=m[1], fold=int(m[2]), dice=float(m[3]), sens=float(m[4]), prec=float(m[5])))
        if line.startswith("ALL DONE") and cur: runs.append(cur); cur = []
    return runs

orig, rerun = read_runs(f"{RES}/train_log.txt"), read_runs(f"{EXT}/train_log_rerun.txt")
if orig and rerun:
    a, b = pd.DataFrame(orig[0]), pd.DataFrame(rerun[-1])
    rep = a.merge(b, on=["cfg", "fold"], suffixes=("_original", "_rerun"))
    rep["dice_diff"] = rep.dice_rerun - rep.dice_original
    rep.to_csv(f"{EXT}/reproduction_folds.csv", index=False)
    print(f"reproduction: {len(rep)} models, mean |fold Dice diff| {rep.dice_diff.abs().mean():.4f}, "
          f"max {rep.dice_diff.abs().max():.4f}")
else:
    print("reproduction: extension/results/train_log_rerun.txt not found, fold comparison skipped")

# per-image Dice and paired tests of the predictions on disk (the re-run, if its .npz files are used)
per_img = pd.DataFrame([dict(cfg=c, img=ids[i], fold=fold_of[i], dice=dice(probs[c][i] > 0.5, gt[i], fov[i]))
                        for c in CFGS for i in range(n)])
per_img.to_csv(f"{EXT}/rerun_dice_per_image.csv", index=False)
tests = []
for a_, b_, name in [("unet_raw", "resunet_raw", "Res U-Net - U-Net (raw)"),
                     ("unet_clahe", "resunet_clahe", "Res U-Net - U-Net (CLAHE)"),
                     ("unet_raw", "unet_clahe", "CLAHE - raw (U-Net)"),
                     ("resunet_raw", "resunet_clahe", "CLAHE - raw (Res U-Net)")]:
    da = per_img[per_img.cfg == a_].sort_values("img").dice.values
    db = per_img[per_img.cfg == b_].sort_values("img").dice.values
    d = db - da
    tests.append(dict(comparison=name, mean_dice_diff=d.mean(), wins=int((d > 0).sum()), of=len(d), p=wilcoxon(d).pvalue))
tests = pd.DataFrame(tests); tests.to_csv(f"{EXT}/rerun_paired_tests.csv", index=False)
print(tests.round(4).to_string(index=False))

# ------------------------------------------------------------ 2. tolerance-aware evaluation
trows, crows = [], []
for c in CFGS:
    acc = {b[0]: np.zeros(3) for b in BINS}       # strict hits, 1-px tolerant hits, total
    skh = {b[0]: np.zeros(2) for b in BINS}       # centreline hits within 1 px, centreline total
    pr = np.zeros(5)                              # TP, pred within 1 px of GT, pred, FP, FP within 2 px of GT
    for i in range(n):
        pred = (probs[c][i] > 0.5) & fov[i]; g = gt[i] & fov[i]
        pred_d = ndi.binary_dilation(pred, TOL1)
        g_d1 = ndi.binary_dilation(g, TOL1); g_d2 = ndi.binary_dilation(g, TOL1, iterations=2)
        w = widthmap[i]; sk = gt_skel[i] & fov[i]
        for name, lo, hi in BINS:
            sel = g & (w > lo) & (w <= hi)
            acc[name] += ((pred & sel).sum(), (pred_d & sel).sum(), sel.sum())
            skh[name] += ((pred_d & sk & sel).sum(), (sk & sel).sum())
        fp = pred & ~g
        pr += ((pred & g).sum(), (pred & g_d1).sum(), pred.sum(), fp.sum(), (fp & g_d2).sum())
        ps = skeletonize(pred)                    # clDice, Shit et al., CVPR 2021
        tprec = (ps & g).sum() / max(ps.sum(), 1); tsens = (sk & pred).sum() / max(sk.sum(), 1)
        crows.append(dict(cfg=c, img=ids[i], dice=dice(probs[c][i] > 0.5, gt[i], fov[i]),
                          cldice=2 * tprec * tsens / max(tprec + tsens, 1e-9)))
    row = dict(cfg=LABEL[c])
    for name, _, _ in BINS:
        s = acc[name]; key = name.split()[0]
        row[f"{key}_strict"] = s[0] / s[2]; row[f"{key}_tol1"] = s[1] / s[2]
        row[f"{key}_centreline_tol1"] = skh[name][0] / skh[name][1]
    row.update(prec_strict=pr[0] / pr[2], prec_tol1=pr[1] / pr[2],
               fp_share_within1px=(pr[1] - pr[0]) / pr[3], fp_share_within2px=pr[4] / pr[3])
    trows.append(row)
tol = pd.DataFrame(trows); tol.to_csv(f"{EXT}/tolerance_metrics.csv", index=False)
print(tol.round(4).T.to_string(header=False))
cl = pd.DataFrame(crows); cl.to_csv(f"{EXT}/cldice_per_image.csv", index=False)
cls = cl.groupby("cfg")[["dice", "cldice"]].mean().loc[CFGS]; cls.index = [LABEL[c] for c in CFGS]
cls.index.name = "config"; cls.to_csv(f"{EXT}/cldice_summary.csv"); print(cls.round(4).to_string())

# ------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(3); wd = 0.2
for j, c in enumerate(CFGS):
    r = tol[tol.cfg == LABEL[c]].iloc[0]
    strict = [r[f"{k}_strict"] for k in ["thin", "medium", "thick"]]
    tol1 = [r[f"{k}_tol1"] for k in ["thin", "medium", "thick"]]
    ax.bar(x + (j - 1.5) * wd, strict, wd, color=COLORS[c], alpha=0.35)
    ax.bar(x + (j - 1.5) * wd, np.subtract(tol1, strict), wd, bottom=strict, color=COLORS[c], label=LABEL[c])
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in BINS]); ax.set_ylim(0, 1); ax.set_ylabel("Sensitivity")
ax.set_title("Strict (light) vs. 1-px tolerant (solid top) sensitivity by vessel width")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/tolerant_width_sensitivity.png", dpi=150); plt.close()
print("written: extension/results/*.csv, extension/figures/tolerant_width_sensitivity.png")
