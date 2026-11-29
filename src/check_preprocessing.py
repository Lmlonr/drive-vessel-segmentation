"""Checks and figure for the preprocessing pipeline in vrs.py.

1. Normalisation: per image, the FOV has mean 0 / std 1 and the background is exactly 0.
2. Augmentation consistency: a sampler is built whose *image* is the vessel mask itself; after the
   random flips / rotations, every image patch must equal its label patch exactly.
3. Alignment on real patches: inside augmented training patches, vessel pixels must be darker than
   their neighbourhood (same check as in explore_data.py).
4. Figure: raw green vs CLAHE vs normalised, and augmented patch pairs with the mask outline.
Usage: python3 src/check_preprocessing.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs

FIG, RES = os.path.join(vrs.ROOT, "figures"), vrs.OUT
ids, rgb, gt, fov = vrs.load_all()
lines = []

# 1. normalisation statistics
for mode in ["raw", "clahe"]:
    stats = []
    for r, f in zip(rgb, fov):
        g = vrs.preprocess(r, f, mode)
        stats.append((g[f].mean(), g[f].std(), np.abs(g[~f]).max(), g.shape == r.shape[:2]))
    s = np.array(stats, float)
    lines.append(f"[{mode}] FOV mean: max |mean| = {np.abs(s[:, 0]).max():.2e}; FOV std: {s[:, 1].min():.4f}-{s[:, 1].max():.4f}; "
                 f"max |background| = {s[:, 2].max():.1f}; size unchanged (584x565): {int(s[:, 3].sum())}/{len(s)}")

# 2. augmentation consistency: image := mask, so augmented image must equal augmented label
masks = [g.astype(np.float32) for g in gt]
smp = vrs.PatchSampler(masks, gt, fov, seed=123)
X, Y = smp.sample(5000)
n_bad = int((X != Y).flatten(1).any(1).sum())
lines.append(f"augmentation consistency: {5000 - n_bad}/5000 patches have identical image and mask after flip/rotation")

# 3. alignment on real augmented patches (CLAHE input)
imgs = [vrs.preprocess(r, f, "clahe") for r, f in zip(rgb, fov)]
smp = vrs.PatchSampler(imgs, gt, fov, seed=7)
X, Y = smp.sample(2000)
X, Y = X[:, 0].numpy(), Y[:, 0].numpy() > 0.5
ok, tot = 0, 0
for x, y in zip(X, Y):
    if y.sum() < 20: continue
    ring = ndi.binary_dilation(y, iterations=2) & ~y
    tot += 1; ok += x[y].mean() < x[ring].mean()
lines.append(f"alignment in augmented patches: vessels darker than surrounding pixels in {ok}/{tot} patches with vessels")
lines.append(f"vessel share in sampled patches: {100*Y.mean():.1f}% (vs 12.5% in the FOV; vessel-centred sampling)")
open(f"{RES}/preprocessing_checks.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# 4. figure
k = ids.index("21")
r, f = rgb[k], fov[k]
g_raw = r[..., 1]
import cv2
g_cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g_raw)
n_raw, n_cl = vrs.preprocess(r, f, "raw"), vrs.preprocess(r, f, "clahe")
fig = plt.figure(figsize=(13, 9.2))
top = [(r, "RGB input"), (g_raw, "Green channel (raw)"), (g_cl, "Green + CLAHE"),
       (n_raw, "Raw, z-score in FOV"), (n_cl, "CLAHE, z-score in FOV")]
for c, (im, t) in enumerate(top):
    ax = fig.add_subplot(3, 5, c + 1)
    ax.imshow(im, cmap=None if im.ndim == 3 else "gray", vmin=(-3 if im.dtype == np.float32 else None),
              vmax=(3 if im.dtype == np.float32 else None))
    ax.set_title(t, fontsize=10); ax.axis("off")
# zoomed crops: show local contrast change
y0, x0 = 300, 60
for c, (im, t) in enumerate([(g_raw, "Zoom: raw"), (g_cl, "Zoom: CLAHE")]):
    ax = fig.add_subplot(3, 5, 6 + c)
    ax.imshow(im[y0:y0 + 120, x0:x0 + 120], cmap="gray"); ax.set_title(t, fontsize=10); ax.axis("off")
ax = fig.add_subplot(3, 5, 8)
ax.imshow(gt[k][y0:y0 + 120, x0:x0 + 120], cmap="gray"); ax.set_title("Zoom: manual mask", fontsize=10); ax.axis("off")
ax = fig.add_subplot(3, 5, (9, 10))
ax.hist(n_raw[f], bins=60, range=(-5, 4), histtype="step", color="#3b6ea8", label="raw")
ax.hist(n_cl[f], bins=60, range=(-5, 4), histtype="step", color="#c0504d", label="CLAHE")
ax.set_title("Normalised intensities inside FOV (image 21)", fontsize=10); ax.legend(frameon=False, fontsize=9)
ax.spines[["top", "right"]].set_visible(False); ax.set_yticks([])
# augmented training patches with mask outline
smp = vrs.PatchSampler(imgs, gt, fov, seed=11)
Xa, Ya = smp.sample(5)
for c in range(5):
    ax = fig.add_subplot(3, 5, 11 + c)
    ax.imshow(Xa[c, 0], cmap="gray", vmin=-3, vmax=3)
    ax.contour(Ya[c, 0].numpy(), levels=[0.5], colors="#00e000", linewidths=0.8)
    ax.set_title(f"Augmented patch {c+1} + mask", fontsize=9); ax.axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/fig0c_preprocessing.png", dpi=110); plt.close()
