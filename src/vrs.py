"""Retinal vessel segmentation on DRIVE: patch U-Net vs patch residual U-Net,
raw vs CLAHE input, image-level k-fold cross-validation.

Usage:
  python3 -I src/vrs.py bench
  python3 -I src/vrs.py run --epochs 6 --patches 6000
"""
import argparse, glob, json, os, sys, time
import numpy as np
import cv2
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data", "training")
OUT = os.path.join(ROOT, "results")
PS = 48          # patch size
STRIDE = 16      # inference stride (overlapping patch stitching)
NFOLDS = 5
SEED = 0
torch.set_num_threads(2)


# ----------------------------------------------------------------- data
def load_all():
    ims = sorted(glob.glob(f"{DATA}/images/*.tif"))
    if not ims:
        sys.exit(f"No DRIVE training images found in {DATA}/images. Download DRIVE and place it as described in README.md (Section 2).")
    ids = [os.path.basename(p).split("_")[0] for p in ims]
    rgb, gt, fov = [], [], []
    for i in ids:
        rgb.append(np.array(Image.open(f"{DATA}/images/{i}_training.tif").convert("RGB")))
        gt.append(np.array(Image.open(f"{DATA}/1st_manual/{i}_manual1.gif")) > 0)
        fov.append(np.array(Image.open(f"{DATA}/mask/{i}_training_mask.gif")) > 0)
    return ids, rgb, gt, fov


def preprocess(rgb, fov, mode):
    """Green channel -> (optional CLAHE) -> z-score inside FOV. Background set to 0."""
    g = rgb[..., 1].copy()
    if mode == "clahe":
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    g = g.astype(np.float32)
    m, s = g[fov].mean(), g[fov].std() + 1e-6
    g = (g - m) / s
    g[~fov] = 0
    return g


def make_folds(n, k, seed):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    return [sorted(perm[i::k].tolist()) for i in range(k)]


class PatchSampler:
    """Random PS x PS patches with centres inside the FOV, from *training images only*."""
    def __init__(self, imgs, gts, fovs, seed):
        self.imgs, self.gts, self.fovs = imgs, gts, fovs
        self.rng = np.random.RandomState(seed)
        # vessel-centred sampling is mixed in to partly offset class imbalance
        self.fov_pts = [np.argwhere(f) for f in fovs]
        self.ves_pts = [np.argwhere(g & f) for g, f in zip(gts, fovs)]

    def sample(self, n, p_vessel=0.5):
        X = np.zeros((n, 1, PS, PS), np.float32); Y = np.zeros((n, 1, PS, PS), np.float32)
        h = PS // 2
        for k in range(n):
            j = self.rng.randint(len(self.imgs))
            pts = self.ves_pts[j] if self.rng.rand() < p_vessel else self.fov_pts[j]
            y, x = pts[self.rng.randint(len(pts))]
            H, W = self.imgs[j].shape
            y = int(np.clip(y, h, H - h)); x = int(np.clip(x, h, W - h))
            a = self.imgs[j][y - h:y + h, x - h:x + h]
            b = self.gts[j][y - h:y + h, x - h:x + h].astype(np.float32)
            # flips / rot90 augmentation (identical on image and label)
            r = self.rng.randint(4)
            a, b = np.rot90(a, r), np.rot90(b, r)
            if self.rng.rand() < 0.5: a, b = a[:, ::-1], b[:, ::-1]
            X[k, 0], Y[k, 0] = a, b
        return torch.from_numpy(X), torch.from_numpy(Y)


# ----------------------------------------------------------------- models
class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                               nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
    def forward(self, x): return self.f(x)


class ResBlock(nn.Module):
    """conv-BN-ReLU-conv-BN + 1x1 projection shortcut, then ReLU."""
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sc = nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o)) if i != o else nn.Identity()
    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), True)
        y = self.b2(self.c2(y))
        return F.relu(y + self.sc(x), True)


class UNet(nn.Module):
    def __init__(self, block, base=16, depth=3):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(1 if i == 0 else ch[i - 1], ch[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in range(depth)])
        self.out = nn.Conv2d(ch[0], 1, 1)
        self.depth = depth
    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < self.depth:
                skips.append(x); x = F.max_pool2d(x, 2)
        for i in reversed(range(self.depth)):
            x = self.up[i](x)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.out(x)


def build(name):
    return UNet(DoubleConv if name == "unet" else ResBlock)


def loss_fn(logit, y):
    bce = F.binary_cross_entropy_with_logits(logit, y)
    p = torch.sigmoid(logit)
    inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    return bce + dice


# ----------------------------------------------------------------- train / predict
def train(model, sampler, epochs, patches, bs=64, lr=2e-3, log=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * (patches // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    model.train(); t0 = time.time(); k = 0
    for ep in range(epochs):
        X, Y = sampler.sample(patches)          # fresh random patches every epoch
        perm = torch.randperm(patches); tot = 0
        for b in range(patches // bs):
            idx = perm[b * bs:(b + 1) * bs]
            opt.zero_grad(); l = loss_fn(model(X[idx]), Y[idx]); l.backward(); opt.step(); sched.step()
            tot += l.item(); k += 1
        if log: log(f"    epoch {ep+1}/{epochs} loss {tot/(patches//bs):.4f} ({time.time()-t0:.0f}s)")
    return model


@torch.no_grad()
def predict(model, img, fov):
    """Overlapping-patch stitching over a full image; returns vessel probability map."""
    model.eval()
    H, W = img.shape
    pad_h = (STRIDE - (H - PS) % STRIDE) % STRIDE; pad_w = (STRIDE - (W - PS) % STRIDE) % STRIDE
    im = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
    Hp, Wp = im.shape
    acc = np.zeros((Hp, Wp), np.float32); cnt = np.zeros((Hp, Wp), np.float32)
    ys = list(range(0, Hp - PS + 1, STRIDE)); xs = list(range(0, Wp - PS + 1, STRIDE))
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), 256):
        c = coords[i:i + 256]
        batch = torch.from_numpy(np.stack([im[y:y + PS, x:x + PS] for y, x in c])[:, None])
        p = torch.sigmoid(model(batch))[:, 0].numpy()
        for (y, x), pp in zip(c, p):
            acc[y:y + PS, x:x + PS] += pp; cnt[y:y + PS, x:x + PS] += 1
    return (acc / np.maximum(cnt, 1))[:H, :W]


def metrics(prob, gt, fov, thr=0.5):
    p = (prob > thr)[fov]; g = gt[fov]
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum(); tn = (~p & ~g).sum()
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), sens=tp / max(tp + fn, 1),
                prec=tp / max(tp + fp, 1), spec=tn / max(tn + fp, 1), acc=(tp + tn) / (tp + tn + fp + fn))


# ----------------------------------------------------------------- main
def run(args):
    os.makedirs(OUT, exist_ok=True)
    ids, rgb, gt, fov = load_all()
    folds = make_folds(len(ids), NFOLDS, SEED)
    json.dump({"ids": ids, "folds": folds}, open(f"{OUT}/folds.json", "w"))
    logf = open(f"{OUT}/train_log.txt", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    for prep in ["raw", "clahe"]:
        imgs = [preprocess(r, f, prep) for r, f in zip(rgb, fov)]
        for mname in ["unet", "resunet"]:
            cfg = f"{mname}_{prep}"
            for fi, test_idx in enumerate(folds):
                pth = f"{OUT}/{cfg}_fold{fi}.npz"
                if os.path.exists(pth): continue
                tr = [i for i in range(len(ids)) if i not in test_idx]
                assert not set(tr) & set(test_idx)          # image-level split guard
                torch.manual_seed(SEED + fi)
                sampler = PatchSampler([imgs[i] for i in tr], [gt[i] for i in tr], [fov[i] for i in tr], SEED + fi)
                model = build(mname)
                log(f"[{cfg}] fold {fi} train={[ids[i] for i in tr][:3]}... test={[ids[i] for i in test_idx]}")
                t0 = time.time()
                train(model, sampler, args.epochs, args.patches, log=log)
                probs = np.stack([predict(model, imgs[i], fov[i]) for i in test_idx]).astype(np.float16)
                ms = [metrics(probs[k].astype(np.float32), gt[i], fov[i]) for k, i in enumerate(test_idx)]
                log(f"[{cfg}] fold {fi} done {time.time()-t0:.0f}s  dice={np.mean([m['dice'] for m in ms]):.4f} "
                    f"sens={np.mean([m['sens'] for m in ms]):.4f} prec={np.mean([m['prec'] for m in ms]):.4f}")
                np.savez_compressed(pth, probs=probs, test_idx=np.array(test_idx))
    log("ALL DONE")


def bench(args):
    ids, rgb, gt, fov = load_all()
    imgs = [preprocess(r, f, "clahe") for r, f in zip(rgb, fov)]
    for name in ["unet", "resunet"]:
        m = build(name)
        print(name, "params", sum(p.numel() for p in m.parameters()))
        s = PatchSampler(imgs[:16], gt[:16], fov[:16], 0)
        t = time.time(); train(m, s, 1, 1280, log=print); print(" train 1280 patches", time.time() - t)
        t = time.time(); p = predict(m, imgs[17], fov[17]); print(" predict 1 image", time.time() - t, p.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--patches", type=int, default=6400)
    a = ap.parse_args()
    {"bench": bench, "run": run}[a.cmd](a)
