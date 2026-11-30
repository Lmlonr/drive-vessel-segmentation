"""Dataset exploration and integrity checks for the DRIVE training set.

Outputs:
  results/data_summary.csv       one row per image (size, class balance, checks)
  results/data_checks.txt        overall checks and statistics
  figures/fig0_dataset_examples.png
  figures/fig0b_class_balance.png
Usage: python3 src/explore_data.py
"""
import glob, hashlib, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA, RES, FIG = f"{ROOT}/data/training", f"{ROOT}/results", f"{ROOT}/figures"
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

ims = sorted(glob.glob(f"{DATA}/images/*_training.tif"))
if not ims:
    raise SystemExit(f"No DRIVE training images found in {DATA}/images. See README.md, Section 2.")
ids = [os.path.basename(p).split("_")[0] for p in ims]
rows, cache, log = [], {}, []
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()

for i in ids:
    paths = {"image": f"{DATA}/images/{i}_training.tif",
             "manual": f"{DATA}/1st_manual/{i}_manual1.gif",
             "fov": f"{DATA}/mask/{i}_training_mask.gif"}
    r = {"id": i}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    r["missing_files"] = ",".join(missing) or "none"
    try:  # corrupted-file check: decode fully
        rgb = np.array(Image.open(paths["image"]).convert("RGB"))
        gt_raw = np.array(Image.open(paths["manual"]))
        fov_raw = np.array(Image.open(paths["fov"]))
        r["decode_ok"] = True
    except Exception as e:
        r["decode_ok"] = False; rows.append(r); log.append(f"{i}: decode error {e}"); continue
    r["height"], r["width"] = rgb.shape[:2]
    r["mask_shape_match"] = gt_raw.shape[:2] == rgb.shape[:2] == fov_raw.shape[:2]
    r["manual_values"] = " ".join(map(str, np.unique(gt_raw)))
    r["fov_values"] = " ".join(map(str, np.unique(fov_raw)))
    gt, fov = gt_raw > 0, fov_raw > 0
    r["fov_pct_of_image"] = 100 * fov.mean()
    r["vessel_pct_of_image"] = 100 * gt.mean()
    r["vessel_pct_in_fov"] = 100 * gt[fov].mean()
    r["vessel_px_outside_fov"] = int((gt & ~fov).sum())
    g = rgb[..., 1].astype(float)
    # alignment check: annotated vessels should be darker than the pixels right next to them
    # (a 3-px ring around the vessel) in the green channel. If the mask is shifted, this drops.
    def local_contrast(m):
        ring = ndi.binary_dilation(m, iterations=3) & ~m & fov
        return g[ring].mean() - g[m & fov].mean()
    r["green_mean_vessel"] = g[gt & fov].mean()
    r["green_mean_background"] = g[~gt & fov].mean()
    r["contrast_aligned"] = local_contrast(gt)
    r["contrast_shifted10"] = local_contrast(np.roll(gt, 10, axis=1))
    r["md5_image"] = md5(paths["image"])
    cache[i] = (rgb, gt, fov)
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(f"{RES}/data_summary.csv", index=False, float_format="%.3f")

# duplicates: exact (md5) and near-duplicates (correlation of 64x64 grey thumbnails)
def thumb(c):
    g = np.array(Image.fromarray(c[0][..., 1]).resize((128, 128)), float)
    f = np.array(Image.fromarray(c[2].astype(np.uint8)).resize((128, 128))) > 0
    v = g[f]; return (v - v.mean()) / v.std(), f
common = np.logical_and.reduce([thumb(c)[1] for c in cache.values()])
thumbs = {}
for i, c in cache.items():
    g = np.array(Image.fromarray(c[0][..., 1]).resize((128, 128)), float)[common]
    thumbs[i] = (g - g.mean()) / g.std()
keys = list(thumbs); maxcorr, pair = -1, None
for a in range(len(keys)):
    for b in range(a + 1, len(keys)):
        c = np.corrcoef(thumbs[keys[a]], thumbs[keys[b]])[0, 1]
        if c > maxcorr: maxcorr, pair = c, (keys[a], keys[b])

allgt = np.concatenate([c[1][c[2]] for c in cache.values()])
lines = [
    f"images: {len(ims)}; with manual mask: {sum(os.path.exists(f'{DATA}/1st_manual/{i}_manual1.gif') for i in ids)}; with FOV mask: {sum(os.path.exists(f'{DATA}/mask/{i}_training_mask.gif') for i in ids)}",
    f"decode errors: {int((~df.decode_ok).sum())}",
    f"image sizes: {sorted(set(zip(df.height, df.width)))}",
    f"all mask shapes match image: {bool(df.mask_shape_match.all())}",
    f"manual mask values: {sorted(set(df.manual_values))}; FOV mask values: {sorted(set(df.fov_values))}",
    f"exact duplicate images (md5): {len(df) - df.md5_image.nunique()}",
    f"most similar pair (green channel inside common FOV, 128x128): {pair} r={maxcorr:.3f}",
    f"vessel % in FOV: mean {df.vessel_pct_in_fov.mean():.2f}, min {df.vessel_pct_in_fov.min():.2f}, max {df.vessel_pct_in_fov.max():.2f}",
    f"vessel % of whole image: mean {df.vessel_pct_of_image.mean():.2f}, min {df.vessel_pct_of_image.min():.2f}, max {df.vessel_pct_of_image.max():.2f}",
    f"pooled inside FOV: vessel {100*allgt.mean():.2f}%, background {100*(1-allgt.mean()):.2f}%, ratio 1:{(1-allgt.mean())/allgt.mean():.1f}",
    f"FOV % of image: mean {df.fov_pct_of_image.mean():.2f}",
    f"vessel pixels outside FOV: total {int(df.vessel_px_outside_fov.sum())}",
    f"vessels darker than their 3-px neighbourhood (green): {int((df.contrast_aligned > 0).sum())}/{len(df)} images; "
    f"mean local contrast aligned {df.contrast_aligned.mean():.1f}, mask shifted 10 px {df.contrast_shifted10.mean():.1f}; "
    f"aligned > shifted in {int((df.contrast_aligned > df.contrast_shifted10).sum())}/{len(df)} images",
] + log
open(f"{RES}/data_checks.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# figure: representative examples (lowest, median, highest vessel fraction)
order = df.sort_values("vessel_pct_in_fov").id.tolist()
pick = [order[0], order[len(order) // 2], order[-1]]
fig, ax = plt.subplots(3, 4, figsize=(12, 9.3))
for r, i in enumerate(pick):
    rgb, gt, fov = cache[i]
    ov = rgb.copy(); ov[gt] = [0, 255, 0]
    vp = df.set_index("id").loc[i, "vessel_pct_in_fov"]
    for c, (im, t) in enumerate([(rgb, f"Image {i} (RGB)"), (rgb[..., 1], "Green channel"),
                                 (gt, f"Manual vessels ({vp:.1f}% of FOV)"), (ov, "Overlay")]):
        ax[r, c].imshow(im, cmap="gray" if im.ndim == 2 else None); ax[r, c].set_title(t, fontsize=10); ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/fig0_dataset_examples.png", dpi=110); plt.close()

# figure: class balance per image
d = df.sort_values("id")
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.bar(d.id, d.vessel_pct_in_fov, color="#3b6ea8")
ax.axhline(d.vessel_pct_in_fov.mean(), color="#444", ls="--", lw=1, label=f"mean {d.vessel_pct_in_fov.mean():.1f}%")
ax.set_xlabel("Image id"); ax.set_ylabel("Vessel pixels (% of FOV)"); ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/fig0b_class_balance.png", dpi=110); plt.close()
