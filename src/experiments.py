"""Rubric 8: transfer-learning stages and one-factor-at-a-time improvements.

Same partitions (outer folds + inner validation split), same patches, same 8-epoch x 6,400-patch
budget, same selection metric (full-image validation Dice, threshold 0.5) and best-checkpoint
saving as src/baseline.py.

Transfer learning (per pretrained encoder):
  stage 1 (epochs 1-4): encoder frozen (requires_grad=False, BatchNorm layers in eval mode so
          their running statistics stay at the ImageNet values); decoder + segmentation head
          trained, one-cycle lr max 2e-3.
  stage 2 (epochs 5-8): the two deepest encoder levels are unfrozen (ResNet-18: layer2, layer3;
          MobileNetV2 / EfficientNet-B0: blocks.2-blocks.4) and fine-tuned together with the
          decoder, one-cycle lr max 2e-4 (10x smaller). BatchNorm layers of the unfrozen blocks
          train normally; BatchNorm layers of the still-frozen early blocks stay in eval mode.
  python3 src/experiments.py tl --enc resnet18 --fold 0

Improvements (baseline U-Net from scratch, raw input; one factor changed per variant):
  aug      extra intensity augmentation (random brightness +-0.2, contrast x[0.8,1.2], gamma-like
           curve, Gaussian noise sigma 0.05) on training patches
  pw3      class weighting: BCE with pos_weight = 3 for vessel pixels (+ soft Dice)
  tversky  BCE + Tversky loss (alpha = 0.3 for false positives, beta = 0.7 for false negatives)
           instead of BCE + soft Dice, to penalise missed (thin) vessels more
  python3 src/experiments.py imp --var aug --fold 0

  python3 src/experiments.py summary
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs, baseline, pretrained
from validate import inner_split
torch.set_num_threads(int(os.environ.get("NT", "2")))

EDIR = os.path.join(vrs.OUT, "experiments")
UNFREEZE = {"resnet18": ["layer2", "layer3"], "mobilenetv2": ["blocks.2", "blocks.3", "blocks.4"],
            "efficientnet_b0": ["blocks.2", "blocks.3", "blocks.4"]}
BS, E, P = 64, 8, int(os.environ.get("PATCHES", "6400"))


# ------------------------------------------------------------------ losses / augmentation
def tversky_loss(logit, y, a=0.3, b=0.7):
    p = torch.sigmoid(logit)
    tp = (p * y).sum((1, 2, 3)); fp = (p * (1 - y)).sum((1, 2, 3)); fn = ((1 - p) * y).sum((1, 2, 3))
    return 1 - ((tp + 1) / (tp + a * fp + b * fn + 1)).mean()


def make_loss(var):
    if var == "pw3":
        pw = torch.tensor(3.0)
        def f(lo, y):
            bce = F.binary_cross_entropy_with_logits(lo, y, pos_weight=pw)
            return bce + (vrs.loss_fn(lo, y) - F.binary_cross_entropy_with_logits(lo, y))
        return f
    if var == "tversky":
        return lambda lo, y: F.binary_cross_entropy_with_logits(lo, y) + tversky_loss(lo, y)
    return vrs.loss_fn


def intensity_aug(X, rng):
    n = X.shape[0]
    c = torch.from_numpy(rng.uniform(0.8, 1.2, (n, 1, 1, 1)).astype(np.float32))
    b = torch.from_numpy(rng.uniform(-0.2, 0.2, (n, 1, 1, 1)).astype(np.float32))
    g = torch.from_numpy(rng.uniform(-0.1, 0.1, (n, 1, 1, 1)).astype(np.float32))   # mild non-linear curve
    X = X * c + b + g * X * X
    return X + 0.05 * torch.randn_like(X)


# ------------------------------------------------------------------ width map for thin-vessel sensitivity
def width_map(g):
    sk = skeletonize(g); dt = ndi.distance_transform_edt(g)
    w_sk = np.where(sk, 2 * dt - 1, 0)
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    return np.where(g, w_sk[iy, ix], 0)


def thin_counts(prob, g, f, w):
    t = g & f & (w <= 2)
    return int(((prob > 0.5) & t).sum()), int(t.sum())


# ------------------------------------------------------------------ freezing helpers
def set_frozen_bn_eval(model, frozen_prefixes, enc):
    """Put BatchNorm layers of frozen encoder parts in eval mode (keep ImageNet running stats)."""
    for n, m in enc.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and any(n == p or n.startswith(p + ".") or p == "*" for p in frozen_prefixes):
            m.eval()


def run(fold, name, builder, stages, loss=vrs.loss_fn, aug=None, enc_getter=None):
    os.makedirs(os.path.join(EDIR, "checkpoints"), exist_ok=True)
    ids, rgb, gt, fov = vrs.load_all()
    imgs = [vrs.preprocess(r, f, "raw") for r, f in zip(rgb, fov)]
    folds = json.load(open(f"{vrs.OUT}/folds.json"))["folds"]
    test = folds[fold]; tr, val = inner_split([i for i in range(len(ids)) if i not in test], fold)
    torch.manual_seed(vrs.SEED + fold); rng = np.random.RandomState(900 + fold)
    sampler = vrs.PatchSampler([imgs[i] for i in tr], [gt[i] for i in tr], [fov[i] for i in tr], vrs.SEED + fold)
    Xt, Yt = vrs.PatchSampler([imgs[i] for i in tr], [gt[i] for i in tr], [fov[i] for i in tr], 500 + fold).sample(1280)
    Xv, Yv = vrs.PatchSampler([imgs[i] for i in val], [gt[i] for i in val], [fov[i] for i in val], 600 + fold).sample(1280)
    model = builder(); enc = enc_getter(model) if enc_getter else None
    hist, best, t0, ep = [], -1, time.time(), 0
    ckpath = f"{EDIR}/checkpoints/{name}_fold{fold}_best.pt"
    for si, st in enumerate(stages):
        # stage set-up: which parameters are trained
        if enc is not None:
            for n, p in enc.named_parameters():
                p.requires_grad = st["unfreeze"] == "*" or any(n.startswith(u + ".") for u in st["unfreeze"])
        params = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in params); n_all = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(params, lr=st["lr"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=st["lr"], total_steps=st["epochs"] * (P // BS))
        frozen = [] if enc is None or st["unfreeze"] == "*" else \
            [n for n, _ in enc.named_children() if n != "blocks" and not any(n == u for u in st["unfreeze"])] + \
            ([f"blocks.{k}" for k in range(len(enc.blocks)) if f"blocks.{k}" not in st["unfreeze"]] if hasattr(enc, "blocks") else [])
        for _ in range(st["epochs"]):
            ep += 1
            model.train()
            if enc is not None: set_frozen_bn_eval(model, frozen, enc)
            X, Y = sampler.sample(P)
            if aug: X = aug(X, rng)
            perm = torch.randperm(P); runl = 0
            for b in range(P // BS):
                idx = perm[b * BS:(b + 1) * BS]
                opt.zero_grad(); l = loss(model(X[idx]), Y[idx]); l.backward(); opt.step(); sched.step(); runl += l.item()
            tl, td = baseline.patch_eval(model, Xt, Yt); vl, vd = baseline.patch_eval(model, Xv, Yv)
            vimg = float(np.mean([vrs.metrics(vrs.predict(model, imgs[i], fov[i]), gt[i], fov[i])["dice"] for i in val]))
            h = dict(epoch=ep, stage=si + 1, trainable_params=n_train, total_params=n_all, train_loss_running=runl / (P // BS),
                     train_loss=tl, train_dice_patch=td, val_loss=vl, val_dice_patch=vd, val_dice_image=vimg, time_s=time.time() - t0)
            if vimg > best:
                best = vimg; h["best"] = True
                torch.save({"state_dict": model.state_dict(), "epoch": ep, "stage": si + 1, "val_dice": vimg, "fold": fold,
                            "model_name": name, "stages": stages}, ckpath)
            hist.append(h); print(f"[{name}] fold {fold} ep {ep} stage {si+1} trainable {n_train}/{n_all} val_dice {vimg:.4f} ({h['time_s']:.0f}s)", flush=True)
    ck = torch.load(ckpath, weights_only=False); model.load_state_dict(ck["state_dict"])
    test_m, thin = [], [0, 0]
    for i in test:
        pr = vrs.predict(model, imgs[i], fov[i]); test_m.append({k: float(v) for k, v in vrs.metrics(pr, gt[i], fov[i]).items()})
        a, b = thin_counts(pr, gt[i], fov[i], width_map(gt[i])); thin[0] += a; thin[1] += b
    # best validation Dice within each stage (frozen vs fine-tuned comparison)
    stage_best = {str(s + 1): max(h["val_dice_image"] for h in hist if h["stage"] == s + 1) for s in range(len(stages))}
    json.dump({"name": name, "fold": fold, "val": [ids[i] for i in val], "test_ids": [ids[i] for i in test], "stages": stages,
               "history": hist, "best_epoch": ck["epoch"], "best_stage": ck["stage"], "best_val_dice": ck["val_dice"],
               "stage_best_val": stage_best, "test": test_m, "thin_detected": thin[0], "thin_total": thin[1]},
              open(f"{EDIR}/{name}_fold{fold}.json", "w"), indent=1)


def thin_for_checkpoint_dir(name, pattern, builder):
    """Thin-vessel sensitivity on the test images for an existing set of best checkpoints."""
    ids, rgb, gt, fov = vrs.load_all(); imgs = [vrs.preprocess(r, f, "raw") for r, f in zip(rgb, fov)]
    folds = json.load(open(f"{vrs.OUT}/folds.json"))["folds"]; det = tot = 0
    for k in range(5):
        m = builder(); m.load_state_dict(torch.load(pattern.format(k=k), weights_only=False)["state_dict"])
        for i in folds[k]:
            a, b = thin_counts(vrs.predict(m, imgs[i], fov[i]), gt[i], fov[i], width_map(gt[i])); det += a; tot += b
    return det / tot


def summary():
    import pandas as pd
    rows = []
    def add(model, setting, H, thin=None):
        d = [np.mean([m["dice"] for m in h["test"]]) for h in H]
        rows.append(dict(model=model, setting=setting, val_dice=np.mean([h["best_val_dice"] for h in H]),
                         test_dice=np.mean(d), test_dice_std=np.std(d),
                         test_sens=np.mean([np.mean([m["sens"] for m in h["test"]]) for h in H]),
                         test_prec=np.mean([np.mean([m["prec"] for m in h["test"]]) for h in H]),
                         thin_sens=thin if thin is not None else (sum(h["thin_detected"] for h in H) / sum(h["thin_total"] for h in H)),
                         best_epoch=np.mean([h["best_epoch"] for h in H]),
                         stage1_val=np.mean([h["stage_best_val"]["1"] for h in H]) if "stage_best_val" in H[0] and "2" in H[0]["stage_best_val"] else np.nan,
                         stage2_val=np.mean([h["stage_best_val"]["2"] for h in H]) if "stage_best_val" in H[0] and "2" in H[0]["stage_best_val"] else np.nan,
                         best_in_stage2=sum(h.get("best_stage", 0) == 2 for h in H)))
    L = lambda pat: [json.load(open(p)) for p in sorted(glob.glob(pat))]
    cache = os.path.join(EDIR, "thin_cache.json"); tc = json.load(open(cache)) if os.path.exists(cache) else {}
    if "baseline" not in tc:
        tc["baseline"] = thin_for_checkpoint_dir("baseline", f"{baseline.BDIR}/checkpoints/unet_raw_fold{{k}}_best.pt", lambda: vrs.build("unet"))
    for e in pretrained.ENCODERS:
        ck = f"{pretrained.PDIR}/checkpoints/{e}_fold{{k}}_best.pt"
        if f"ft_{e}" not in tc and os.path.exists(ck.format(k=0)):
            tc[f"ft_{e}"] = thin_for_checkpoint_dir(e, ck, lambda e=e: pretrained.build(e, pretrained=False))
    json.dump(tc, open(cache, "w"), indent=1)
    add("U-Net (scratch)", "baseline: BCE + soft Dice", L(f"{baseline.BDIR}/history_fold*.json"), tc["baseline"])
    for v, lab in [("aug", "+ extra intensity augmentation"), ("pw3", "+ class weighting (pos_weight 3)"), ("tversky", "loss: BCE + Tversky (0.3/0.7)")]:
        H = L(f"{EDIR}/imp_{v}_fold*.json")
        if H: add("U-Net (scratch)", lab, H)
    for e, (_, _, disp) in pretrained.ENCODERS.items():
        H = L(f"{EDIR}/tl_{e}_fold*.json")
        if H: add(disp, "two-stage: frozen encoder -> fine-tune later blocks", H)
        H = [json.load(open(p)) for p in sorted(glob.glob(f"{pretrained.PDIR}/{e}_history_fold*.json"))]
        if H: add(disp, "full fine-tuning from epoch 1 (rubric 7)", H, tc.get(f"ft_{e}"))
    df = pd.DataFrame(rows); df.to_csv(f"{EDIR}/summary.csv", index=False, float_format="%.4f"); print(df.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--enc", default="resnet18")
    ap.add_argument("--var", default="aug"); ap.add_argument("--fold", type=int, default=0); a = ap.parse_args()
    if a.cmd == "tl":
        stages = [dict(epochs=4, lr=2e-3, unfreeze=[]), dict(epochs=4, lr=2e-4, unfreeze=UNFREEZE[a.enc])]
        run(a.fold, f"tl_{a.enc}", lambda: pretrained.build(a.enc), stages, enc_getter=lambda m: m.net.encoder.model)
    elif a.cmd == "imp":
        run(a.fold, f"imp_{a.var}", lambda: vrs.build("unet"), [dict(epochs=8, lr=2e-3, unfreeze="*")],
            loss=make_loss(a.var), aug=intensity_aug if a.var == "aug" else None)
    else:
        summary()
