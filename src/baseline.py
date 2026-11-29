"""Baseline CNN: plain U-Net on raw (green-channel) input.

  python3 src/baseline.py sanity           # small trial: shapes, labels, loss, prediction format, overfit one batch
  python3 src/baseline.py train --fold 0   # train with per-epoch train/val curves and best-checkpoint saving
  python3 src/baseline.py summary          # curves figure + summary csv

Uses the same outer folds (results/folds.json) and inner validation split (src/validate.py) as the
rest of the project: 13 training / 3 validation / 4 test images per fold.
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs
from validate import inner_split
torch.set_num_threads(int(os.environ.get("NT", "2")))

CFG = dict(model="unet", input="raw", optimizer="Adam (betas 0.9, 0.999, no weight decay)",
           lr_schedule="one-cycle, max lr 2e-3", max_lr=2e-3, batch_size=64, epochs=8,
           patches_per_epoch=6400, patch_size=vrs.PS, loss="binary cross-entropy + soft Dice",
           seed="torch/numpy seed = 0 + fold; fold split seed 0; validation split seed 1000 + fold",
           selection_metric="mean full-image Dice on the 3 validation images (threshold 0.5)",
           stopping_rule="fixed 8 epochs (one-cycle schedule); the checkpoint of the epoch with the highest validation Dice is kept")
BDIR = os.path.join(vrs.OUT, "baseline"); CDIR = os.path.join(BDIR, "checkpoints")
FIG = os.path.join(vrs.ROOT, "figures")


def patch_eval(model, X, Y, bs=256):
    """Loss and Dice (threshold 0.5) on a fixed set of patches, without augmentation randomness."""
    model.eval(); L, inter, den = 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lo = model(X[i:i + bs]); y = Y[i:i + bs]
            L += vrs.loss_fn(lo, y).item() * len(y)
            p = (torch.sigmoid(lo) > 0.5).float()
            inter += (p * y).sum().item(); den += (p.sum() + y.sum()).item()
    return L / len(X), 2 * inter / max(den, 1)


def sanity():
    lines = []
    ids, rgb, gt, fov = vrs.load_all()
    imgs = [vrs.preprocess(r, f, "raw") for r, f in zip(rgb, fov)]
    torch.manual_seed(0)
    s = vrs.PatchSampler(imgs[:13], gt[:13], fov[:13], 0)
    X, Y = s.sample(64)
    m = vrs.build("unet")
    lines.append(f"parameters: {sum(p.numel() for p in m.parameters()):,}")
    lines.append(f"input batch: {tuple(X.shape)} {X.dtype}; label batch: {tuple(Y.shape)} {Y.dtype}; label values: {sorted(torch.unique(Y).tolist())}")
    out = m(X)
    lines.append(f"output (logits): {tuple(out.shape)}; same spatial size as input: {out.shape == Y.shape}")
    l0 = vrs.loss_fn(out, Y).item()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(out, Y).item()
    lines.append(f"initial loss: {l0:.4f} (BCE part {bce:.4f}, ln 2 = 0.6931; soft Dice part {l0 - bce:.4f}, close to 1 for an untrained model)")
    # loss sanity: perfect prediction -> loss near 0, inverted prediction -> high loss
    perfect = (Y * 2 - 1) * 20
    lines.append(f"loss with perfect logits: {vrs.loss_fn(perfect, Y).item():.4f}; with inverted logits: {vrs.loss_fn(-perfect, Y).item():.4f}")
    # overfit one batch
    opt = torch.optim.Adam(m.parameters(), lr=2e-3); m.train()
    for it in range(150):
        opt.zero_grad(); l = vrs.loss_fn(m(X), Y); l.backward(); opt.step()
    lo, dc = patch_eval(m, X, Y)
    lines.append(f"overfit one batch of 64 patches, 150 steps: loss {l0:.4f} -> {lo:.4f}, Dice {dc:.4f}")
    p = vrs.predict(m, imgs[15], fov[15])
    lines.append(f"full-image prediction: shape {p.shape} (image {imgs[15].shape}), dtype {p.dtype}, range [{p.min():.3f}, {p.max():.3f}]; "
                 f"binary mask = prob > 0.5 -> values {sorted(np.unique(p > 0.5).tolist())}")
    os.makedirs(BDIR, exist_ok=True)
    open(f"{BDIR}/sanity_check.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


def train_fold(fold, name="unet_raw", builder=lambda: vrs.build("unet"), outdir=None, to_input=None):
    """Generic trainer, also used by src/pretrained.py (builder = model factory, to_input = channel adaptation)."""
    outdir = outdir or BDIR; cdir = os.path.join(outdir, "checkpoints"); os.makedirs(cdir, exist_ok=True)
    ids, rgb, gt, fov = vrs.load_all()
    imgs = [vrs.preprocess(r, f, CFG["input"]) for r, f in zip(rgb, fov)]
    folds = json.load(open(f"{vrs.OUT}/folds.json"))["folds"]
    test = folds[fold]; tr, val = inner_split([i for i in range(len(ids)) if i not in test], fold)
    torch.manual_seed(vrs.SEED + fold)
    sampler = vrs.PatchSampler([imgs[i] for i in tr], [gt[i] for i in tr], [fov[i] for i in tr], vrs.SEED + fold)
    # fixed monitoring sets (own RNG, so the training sampler is not affected)
    Xt, Yt = vrs.PatchSampler([imgs[i] for i in tr], [gt[i] for i in tr], [fov[i] for i in tr], 500 + fold).sample(1280)
    Xv, Yv = vrs.PatchSampler([imgs[i] for i in val], [gt[i] for i in val], [fov[i] for i in val], 600 + fold).sample(1280)
    if to_input is not None:
        Xt, Xv = to_input(Xt), to_input(Xv)
    model = builder(); bs, E, P = CFG["batch_size"], CFG["epochs"], CFG["patches_per_epoch"]
    opt = torch.optim.Adam(model.parameters(), lr=CFG["max_lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["max_lr"], total_steps=E * (P // bs))
    hist, best, t0 = [], -1, time.time()
    for ep in range(1, E + 1):
        model.train(); X, Y = sampler.sample(P)
        if to_input is not None: X = to_input(X)
        perm = torch.randperm(P); run = 0
        for b in range(P // bs):
            idx = perm[b * bs:(b + 1) * bs]
            opt.zero_grad(); l = vrs.loss_fn(model(X[idx]), Y[idx]); l.backward(); opt.step(); sched.step(); run += l.item()
        tl, td = patch_eval(model, Xt, Yt); vl, vd = patch_eval(model, Xv, Yv)
        vimg = float(np.mean([vrs.metrics(vrs.predict(model, imgs[i], fov[i]), gt[i], fov[i])["dice"] for i in val]))
        h = dict(epoch=ep, train_loss_running=run / (P // bs), train_loss=tl, train_dice_patch=td,
                 val_loss=vl, val_dice_patch=vd, val_dice_image=vimg, lr_end=sched.get_last_lr()[0], time_s=time.time() - t0)
        if vimg > best:
            best = vimg; h["best"] = True
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_dice": vimg, "fold": fold, "config": CFG, "model_name": name},
                       f"{cdir}/{name}_fold{fold}_best.pt")
        hist.append(h); print(f"fold {fold} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in h.items()), flush=True)
    ck = torch.load(f"{cdir}/{name}_fold{fold}_best.pt"); model.load_state_dict(ck["state_dict"])
    test_m = [vrs.metrics(vrs.predict(model, imgs[i], fov[i]), gt[i], fov[i]) for i in test]
    json.dump({"fold": fold, "train": [ids[i] for i in tr], "val": [ids[i] for i in val], "test": [ids[i] for i in test],
               "history": hist, "best_epoch": ck["epoch"], "best_val_dice": ck["val_dice"],
               "test": [{k: float(v) for k, v in m.items()} for m in test_m]},
              open(f"{outdir}/history_fold{fold}.json" if name == "unet_raw" else f"{outdir}/{name}_history_fold{fold}.json", "w"), indent=1)


def summary():
    import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    H = [json.load(open(p)) for p in sorted(glob.glob(f"{BDIR}/history_fold*.json"))]
    rows = [dict(fold=h["fold"] + 1, best_epoch=h["best_epoch"], best_val_dice=h["best_val_dice"],
                 test_dice=np.mean([m["dice"] for m in h["test"]]), test_sens=np.mean([m["sens"] for m in h["test"]]),
                 test_prec=np.mean([m["prec"] for m in h["test"]])) for h in H]
    df = pd.DataFrame(rows); df.to_csv(f"{BDIR}/baseline_summary.csv", index=False, float_format="%.4f"); print(df.to_string())
    print("mean", df.mean().round(4).to_dict(), "std", df.std(ddof=0).round(4).to_dict())
    json.dump(CFG, open(f"{BDIR}/config.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ep = np.arange(1, 9)
    for key, a, lab in [("loss", ax[0], "Loss (BCE + soft Dice)"), ("dice", ax[1], "Dice")]:
        for split, col in [("train", "#3b6ea8"), ("val", "#c0504d")]:
            k = f"{split}_{key}" if key == "loss" else f"{split}_dice_patch"
            M = np.array([[e[k] for e in h["history"]] for h in H])
            for row in M: a.plot(ep, row, color=col, alpha=0.25, lw=0.8)
            a.plot(ep, M.mean(0), color=col, lw=2, label=f"{split} (patches), mean of 5 folds")
        if key == "dice":
            M = np.array([[e["val_dice_image"] for e in h["history"]] for h in H])
            a.plot(ep, M.mean(0), color="#c0504d", lw=2, ls="--", label="val (full images), selection metric")
            for h in H: a.plot(h["best_epoch"], h["best_val_dice"], "o", color="#c0504d", ms=4)
        a.set_xlabel("Epoch"); a.set_ylabel(lab); a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig0d_baseline_curves.png", dpi=110); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    {"sanity": sanity, "train": lambda: train_fold(a.fold), "summary": summary}[a.cmd]()
