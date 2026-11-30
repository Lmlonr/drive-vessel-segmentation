"""Final evaluation of the final comparison models on the held-out test folds.

Models and checkpoints were fixed beforehand on validation data (Section 6.6); nothing here
changes a model, a threshold (0.5) or a checkpoint. Every model is evaluated with exactly the
same procedure: each of the 20 images is predicted by the model of the fold in which it is a
test image (best-validation checkpoint), with 48 x 48 sliding windows (stride 16), and the
metrics are computed inside the FOV.

  python3 src/final_eval.py            # metrics, timing, figures -> results/final/, figures/fig7*-fig9*
Checkpoints are read from results/baseline/checkpoints and results/pretrained/checkpoints.
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs, baseline, pretrained
from experiments import width_map

FDIR = os.path.join(vrs.OUT, "final"); FIG = os.path.join(vrs.ROOT, "figures"); os.makedirs(FDIR, exist_ok=True)
MODELS = [  # key, label, builder, checkpoint pattern
    ("unet", "U-Net (scratch)", lambda: vrs.build("unet"), f"{baseline.BDIR}/checkpoints/unet_raw_fold{{k}}_best.pt"),
    ("resnet18", "U-Net + ResNet-18", lambda: pretrained.build("resnet18", False), f"{pretrained.PDIR}/checkpoints/resnet18_fold{{k}}_best.pt"),
    ("mobilenetv2", "U-Net + MobileNetV2", lambda: pretrained.build("mobilenetv2", False), f"{pretrained.PDIR}/checkpoints/mobilenetv2_fold{{k}}_best.pt"),
    ("efficientnet_b0", "U-Net + EfficientNet-B0", lambda: pretrained.build("efficientnet_b0", False), f"{pretrained.PDIR}/checkpoints/efficientnet_b0_fold{{k}}_best.pt"),
]


def per_image(prob, g, f, w):
    p = (prob > 0.5); P, G = p[f], g[f]
    tp = (P & G).sum(); fp = (P & ~G).sum(); fn = (~P & G).sum(); tn = (~P & ~G).sum()
    r = dict(dice=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn), sens=tp / (tp + fn), prec=tp / (tp + fp),
             spec=tn / (tn + fp), acc=(tp + tn) / (tp + tn + fp + fn))
    for name, m in [("thin", (w > 0) & (w <= 2)), ("medium", (w > 2) & (w <= 4)), ("thick", w > 4)]:
        mm = m & f; r[f"{name}_tp"] = int((p & mm).sum()); r[f"{name}_n"] = int(mm.sum())
    # false positives: on the boundary (within 2 px of a reference vessel) or isolated
    near = ndi.binary_dilation(g, iterations=2) & ~g
    r["fp_boundary"] = int((p & near & f).sum()); r["fp_total"] = int(fp)
    return r


def main():
    torch.set_num_threads(4)
    ids, rgb, gt, fov = vrs.load_all()
    imgs = [vrs.preprocess(r, f, "raw") for r, f in zip(rgb, fov)]
    folds = json.load(open(f"{vrs.OUT}/folds.json"))["folds"]
    W = [width_map(g) for g in gt]
    probs, rows, info = {}, [], []
    for key, label, build, pat in MODELS:
        P = [None] * len(ids)
        for k, test in enumerate(folds):
            m = build(); m.load_state_dict(torch.load(pat.format(k=k), weights_only=False)["state_dict"]); m.eval()
            for i in test: P[i] = vrs.predict(m, imgs[i], fov[i])
        probs[key] = P
        for i in range(len(ids)):
            rows.append(dict(model=key, image=ids[i], fold=next(k for k, t in enumerate(folds) if i in t) + 1,
                             **per_image(P[i], gt[i], fov[i], W[i])))
        auc = roc_auc_score(np.concatenate([gt[i][fov[i]] for i in range(len(ids))]),
                            np.concatenate([P[i][fov[i]] for i in range(len(ids))]))
        # size and inference time on the same CPU (4 threads), full 584 x 565 image, after warm-up
        m = build(); m.eval(); n_par = sum(p.numel() for p in m.parameters())
        size_mb = os.path.getsize(pat.format(k=0)) / 2 ** 20
        info.append(dict(model=key, label=label, params=n_par, checkpoint_mb=size_mb, auc=auc))
        print(label, f"params {n_par} auc {auc:.4f}", flush=True)
    # inference time: all models interleaved (3 rounds x 3 images) after one warm-up, median
    nets = {key: build() for key, _, build, _ in MODELS}; T = {k: [] for k in nets}
    for m in nets.values(): m.eval(); vrs.predict(m, imgs[0], fov[0])
    for _ in range(3):
        for k, m in nets.items():
            for i in range(3):
                t = time.perf_counter(); vrs.predict(m, imgs[i], fov[i]); T[k].append(time.perf_counter() - t)
    for d in info: d["infer_s"] = float(np.median(T[d["model"]]))
    df = pd.DataFrame(rows); df.to_csv(f"{FDIR}/per_image_metrics.csv", index=False, float_format="%.5f")
    inf = pd.DataFrame(info).set_index("model")
    S = []
    for key, label, _, _ in MODELS:
        d = df[df.model == key]; fm = d.groupby("fold")[["dice", "iou"]].mean()
        s = dict(model=label, params_M=inf.loc[key, "params"] / 1e6, checkpoint_MB=inf.loc[key, "checkpoint_mb"],
                 infer_s=inf.loc[key, "infer_s"], dice=d.dice.mean(), dice_fold_std=fm.dice.std(ddof=0),
                 iou=d.iou.mean(), iou_fold_std=fm.iou.std(ddof=0), sens=d.sens.mean(), prec=d.prec.mean(), spec=d.spec.mean(),
                 auc=inf.loc[key, "auc"])
        for w in ["thin", "medium", "thick"]: s[f"sens_{w}"] = d[f"{w}_tp"].sum() / d[f"{w}_n"].sum()
        s["fp_on_boundary_pct"] = 100 * d.fp_boundary.sum() / d.fp_total.sum()
        fn_tot = sum(d[f"{w}_n"].sum() - d[f"{w}_tp"].sum() for w in ["thin", "medium", "thick"])
        s["fn_thin_pct"] = 100 * (d.thin_n.sum() - d.thin_tp.sum()) / fn_tot
        if key != "unet":
            b = df[df.model == "unet"].dice.values; x = d.dice.values
            s["dice_vs_scratch"] = (x - b).mean(); s["improved_images"] = int((x > b).sum()); s["wilcoxon_p"] = wilcoxon(x, b).pvalue
        S.append(s)
    S = pd.DataFrame(S); S.to_csv(f"{FDIR}/final_comparison.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250); print(S.round(4).to_string())
    figures(ids, rgb, gt, fov, probs, df)


def err_rgb(prob, g, f):
    p = prob > 0.5; o = np.zeros(g.shape + (3,), np.uint8)
    o[p & g] = [255, 255, 255]; o[~p & g] = [230, 40, 40]; o[p & ~g] = [40, 120, 255]; o[~f] = [0, 0, 0]
    return o


def figures(ids, rgb, gt, fov, probs, df):
    final = "efficientnet_b0"
    d = df[df.model == final].reset_index(drop=True)
    best, worst = d.dice.idxmax(), d.dice.idxmin()
    med = (d.dice - d.dice.median()).abs().idxmin()
    fig, ax = plt.subplots(3, 4, figsize=(13, 10))
    for r, (i, tag) in enumerate([(best, "best"), (med, "median"), (worst, "worst")]):
        u = df[(df.model == "unet") & (df.image == ids[i])].dice.values[0]
        panels = [(rgb[i], f"Image {ids[i]} ({tag} for EfficientNet-B0)"), (gt[i], "Reference mask"),
                  (err_rgb(probs["unet"][i], gt[i], fov[i]), f"U-Net scratch, Dice {u:.3f}"),
                  (err_rgb(probs[final][i], gt[i], fov[i]), f"EfficientNet-B0, Dice {d.dice[i]:.3f}")]
        for c, (im, t) in enumerate(panels):
            ax[r, c].imshow(im, cmap="gray" if im.ndim == 2 else None); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis("off")
    plt.suptitle("White: correct vessel   Red: missed vessel (FN)   Blue: false vessel (FP)", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig7_final_success_failure.png", dpi=100); plt.close()
    # zooms on three typical difficult regions (fixed coordinates, row, col of the crop centre)
    reg = [("34", "bright atrophic area: wide vessels missed", 390, 170),
           ("38", "optic disc: boundary false positives", 300, 515),
           ("38", "thin vessels near the macula", 400, 270)]
    fig, ax = plt.subplots(3, 4, figsize=(13, 10)); h = 50
    for r, (iid, name, y, x) in enumerate(reg):
        i = ids.index(iid); g = gt[i]
        y = int(np.clip(y, h, g.shape[0] - h)); x = int(np.clip(x, h, g.shape[1] - h)); sl = (slice(y - h, y + h), slice(x - h, x + h))
        for c, (im, t) in enumerate([(rgb[i][sl], f"Image {iid}: {name}"), (g[sl], "Reference"),
                                     (err_rgb(probs["unet"][i], g, fov[i])[sl], "U-Net scratch"),
                                     (err_rgb(probs["efficientnet_b0"][i], g, fov[i])[sl], "EfficientNet-B0")]):
            ax[r, c].imshow(im, cmap="gray" if im.ndim == 2 else None, interpolation="nearest"); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis("off")
    plt.tight_layout(); plt.savefig(f"{FIG}/fig8_final_difficult_regions.png", dpi=100); plt.close()
    # per-image Dice, all models
    fig, ax = plt.subplots(figsize=(10, 3.6))
    order = df[df.model == "unet"].sort_values("dice").image.tolist(); x = np.arange(len(order))
    for (key, label, _, _), col, mk in zip(MODELS, ["#444444", "#3b6ea8", "#c0504d", "#5a9e5a"], ["o", "s", "^", "D"]):
        dd = df[df.model == key].set_index("image").loc[order]
        ax.plot(x, dd.dice, mk, color=col, ms=4, label=label)
    ax.set_xticks(x, order, fontsize=8); ax.set_xlabel("Test image (sorted by scratch U-Net Dice)"); ax.set_ylabel("Dice")
    ax.legend(frameon=False, fontsize=8, ncol=4); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig9_final_per_image_dice.png", dpi=110); plt.close()
    json.dump({"best": ids[best], "median": ids[med], "worst": ids[worst], "zoom_regions": reg},
              open(f"{FDIR}/figure_selection.json", "w"))


if __name__ == "__main__":
    main()
