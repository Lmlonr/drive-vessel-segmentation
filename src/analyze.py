"""Aggregate out-of-fold predictions: metrics tables, width-stratified sensitivity, stats, figures."""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from skimage.morphology import skeletonize
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA, RES, FIG = f"{ROOT}/data/training", f"{ROOT}/results", f"{ROOT}/figures"
os.makedirs(FIG, exist_ok=True)
CFGS = ["unet_raw", "unet_clahe", "resunet_raw", "resunet_clahe"]
LABEL = {"unet_raw": "U-Net / raw", "unet_clahe": "U-Net / CLAHE",
         "resunet_raw": "Res U-Net / raw", "resunet_clahe": "Res U-Net / CLAHE"}
BINS = [("thin (1-2 px)", 1, 2), ("medium (3-4 px)", 3, 4), ("thick (>=5 px)", 5, 99)]

meta = json.load(open(f"{RES}/folds.json")); ids, folds = meta["ids"], meta["folds"]
n = len(ids)
gt = [np.array(Image.open(f"{DATA}/1st_manual/{i}_manual1.gif")) > 0 for i in ids]
fov = [np.array(Image.open(f"{DATA}/mask/{i}_training_mask.gif")) > 0 for i in ids]
rgb = [np.array(Image.open(f"{DATA}/images/{i}_training.tif").convert("RGB")) for i in ids]

# vessel width map: each GT vessel pixel gets the local width (2*DT-1) of its nearest skeleton pixel
widthmap = []
for g in gt:
    sk = skeletonize(g); dt = ndi.distance_transform_edt(g)
    w_sk = np.where(sk, 2 * dt - 1, 0)
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    widthmap.append(np.where(g, w_sk[iy, ix], 0))

probs = {}
for c in CFGS:
    P = [None] * n
    for fi in range(len(folds)):
        z = np.load(f"{RES}/{c}_fold{fi}.npz")
        for k, i in enumerate(z["test_idx"]): P[int(i)] = z["probs"][k].astype(np.float32)
    assert all(p is not None for p in P), c
    probs[c] = P
fold_of = {i: fi for fi, f in enumerate(folds) for i in f}


def m(prob, g, f, thr=0.5):
    p = (prob > thr)[f]; t = g[f]
    tp = (p & t).sum(); fp = (p & ~t).sum(); fn = (~p & t).sum(); tn = (~p & ~t).sum()
    return dict(dice=2 * tp / (2 * tp + fp + fn), sens=tp / (tp + fn), prec=tp / (tp + fp), spec=tn / (tn + fp))


rows = []
for c in CFGS:
    for i in range(n):
        r = m(probs[c][i], gt[i], fov[i]); r.update(cfg=c, img=ids[i], fold=fold_of[i]); rows.append(r)
per_img = pd.DataFrame(rows); per_img.to_csv(f"{RES}/metrics_per_image.csv", index=False)

# summary: mean +- std across the 5 folds (fold mean of per-image metric) and across images
srows = []
for c in CFGS:
    d = per_img[per_img.cfg == c]; fm = d.groupby("fold")[["dice", "sens", "prec"]].mean()
    allp = np.concatenate([probs[c][i][fov[i]] for i in range(n)]); allg = np.concatenate([gt[i][fov[i]] for i in range(n)])
    rs = {"config": LABEL[c]}
    for k in ["dice", "sens", "prec"]:
        rs[k] = f"{fm[k].mean():.4f} ± {fm[k].std(ddof=1):.4f}"
    rs["spec"] = f"{d.spec.mean():.4f}"; rs["AUC (pooled)"] = f"{roc_auc_score(allg, allp):.4f}"
    srows.append(rs)
summ = pd.DataFrame(srows); summ.to_csv(f"{RES}/summary.csv", index=False)
print(summ.to_string(index=False))

# paired tests over the 20 images
tests = []
def paired(a, b, name):
    da = per_img[per_img.cfg == a].sort_values("img").dice.values; db = per_img[per_img.cfg == b].sort_values("img").dice.values
    d = db - da; st = wilcoxon(d)
    tests.append(dict(comparison=name, mean_dice_diff=d.mean(), wins=int((d > 0).sum()), of=len(d), p=st.pvalue))
paired("unet_raw", "resunet_raw", "Res U-Net - U-Net (raw)")
paired("unet_clahe", "resunet_clahe", "Res U-Net - U-Net (CLAHE)")
paired("unet_raw", "unet_clahe", "CLAHE - raw (U-Net)")
paired("resunet_raw", "resunet_clahe", "CLAHE - raw (Res U-Net)")
tests = pd.DataFrame(tests); tests.to_csv(f"{RES}/paired_tests.csv", index=False); print(tests.to_string(index=False))

# width-stratified sensitivity (pooled GT pixels from out-of-fold predictions)
wrows = []
for c in CFGS:
    for name, lo, hi in BINS:
        tp = fn = 0
        for i in range(n):
            sel = gt[i] & fov[i] & (widthmap[i] >= lo - 0.5) & (widthmap[i] <= hi + 0.5) if hi < 99 else gt[i] & fov[i] & (widthmap[i] >= lo - 0.5)
            if name.startswith("thin"): sel = gt[i] & fov[i] & (widthmap[i] <= 2.5)
            if name.startswith("medium"): sel = gt[i] & fov[i] & (widthmap[i] > 2.5) & (widthmap[i] <= 4.5)
            if name.startswith("thick"): sel = gt[i] & fov[i] & (widthmap[i] > 4.5)
            hit = probs[c][i] > 0.5
            tp += (hit & sel).sum(); fn += (~hit & sel).sum()
        wrows.append(dict(cfg=LABEL[c], width=name, sens=tp / (tp + fn), n_pix=int(tp + fn)))
wdf = pd.DataFrame(wrows); wdf.to_csv(f"{RES}/width_sensitivity.csv", index=False)
wp = wdf.pivot(index="cfg", columns="width", values="sens").loc[[LABEL[c] for c in CFGS]]
print(wp.round(4).to_string())
tot = {}
for name in [b[0] for b in BINS]:
    tot[name] = int(wdf[(wdf.width == name) & (wdf.cfg == LABEL["unet_raw"])].n_pix.iloc[0])
print("GT pixel share:", {k: round(v / sum(tot.values()), 3) for k, v in tot.items()})

# share of all missed vessel pixels that are thin (per config)
miss = []
for c in CFGS:
    tot_miss = {b[0]: 0 for b in BINS}
    for i in range(n):
        fnm = gt[i] & fov[i] & ~(probs[c][i] > 0.5)
        w = widthmap[i]
        tot_miss["thin (1-2 px)"] += (fnm & (w <= 2.5)).sum()
        tot_miss["medium (3-4 px)"] += (fnm & (w > 2.5) & (w <= 4.5)).sum()
        tot_miss["thick (>=5 px)"] += (fnm & (w > 4.5)).sum()
    s = sum(tot_miss.values()); miss.append(dict(cfg=LABEL[c], **{k: v / s for k, v in tot_miss.items()}))
miss = pd.DataFrame(miss); miss.to_csv(f"{RES}/missed_pixel_width_share.csv", index=False); print(miss.round(3).to_string(index=False))

# ---------------- figures
colors = {"unet_raw": "#888780", "unet_clahe": "#378ADD", "resunet_raw": "#D4537E", "resunet_clahe": "#1D9E75"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, k, t in zip(ax, ["dice", "sens", "prec"], ["Dice", "Sensitivity", "Precision"]):
    vals = [per_img[per_img.cfg == c][k].values for c in CFGS]
    a.boxplot(vals, tick_labels=["U-Net\nraw", "U-Net\nCLAHE", "ResU\nraw", "ResU\nCLAHE"], showmeans=True)
    a.set_title(t + " (per image, out-of-fold)"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_metrics_boxplots.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(3); wd = 0.2
for j, c in enumerate(CFGS):
    ax.bar(x + (j - 1.5) * wd, [wp.loc[LABEL[c], b[0]] for b in BINS], wd, label=LABEL[c], color=colors[c])
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in BINS]); ax.set_ylabel("Sensitivity"); ax.set_ylim(0, 1)
ax.set_title("Vessel sensitivity by local vessel width"); ax.legend(); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_width_sensitivity.png", dpi=150); plt.close()

# qualitative: best-config vs others on a representative image, FN/FP overlay
best = max(CFGS, key=lambda c: per_img[per_img.cfg == c].dice.mean())
d = per_img[per_img.cfg == best].set_index("img").dice
sel = [d.idxmax(), d.index[(d - d.median()).abs().argmin()], d.idxmin()]
def overlay(i, c):
    pred = probs[c][i] > 0.5; g = gt[i]; o = np.zeros(g.shape + (3,), np.uint8)
    o[g & pred] = (255, 255, 255); o[g & ~pred] = (255, 60, 60); o[~g & pred & fov[i]] = (60, 140, 255)
    return o
fig, ax = plt.subplots(len(sel), 4, figsize=(14, 3.6 * len(sel)))
for r, iid in enumerate(sel):
    i = ids.index(iid)
    for a, im, t in zip(ax[r], [rgb[i], gt[i], probs[best][i] > 0.5, overlay(i, best)],
                        [f"image {iid}", "ground truth", f"prediction ({LABEL[best]})", "white=TP red=missed blue=false"]):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_qualitative.png", dpi=130); plt.close()

# zoomed crop: thin vessels, all four configs
i = ids.index(sel[1]); g = gt[i]
ww = widthmap[i]; ys, xs = np.where((ww > 0) & (ww <= 2.5) & fov[i]); cy, cx = int(np.median(ys)), int(np.median(xs))
y0, x0 = np.clip(cy - 60, 0, 584 - 120), np.clip(cx - 60, 0, 565 - 120); sl = (slice(y0, y0 + 120), slice(x0, x0 + 120))
fig, ax = plt.subplots(1, 6, figsize=(17, 3.2))
ax[0].imshow(rgb[i][sl]); ax[0].set_title("image crop", fontsize=9)
ax[1].imshow(g[sl], cmap="gray"); ax[1].set_title("ground truth", fontsize=9)
for a, c in zip(ax[2:], CFGS):
    a.imshow(overlay(i, c)[sl]); a.set_title(LABEL[c], fontsize=9)
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_zoom_thin_vessels.png", dpi=140); plt.close()

# width distribution figure
allw = np.concatenate([widthmap[i][gt[i] & fov[i]] for i in range(n)])
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.hist(allw, bins=np.arange(0.5, 14.5, 1), color="#534AB7"); ax.set_xlabel("local vessel width (px)")
ax.set_ylabel("GT vessel pixels"); ax.set_title("Vessel width distribution (DRIVE training GT)"); plt.tight_layout()
plt.savefig(f"{FIG}/fig5_width_hist.png", dpi=140); plt.close()
print("best config:", best, "| images shown:", sel)
