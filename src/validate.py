"""Nested validation: inside every outer cross-validation fold, the 16 training images are split
into 13 inner-training and 3 validation images (image level, before any patch is drawn).
The model is trained on the 13 images; the number of epochs (4-8) and the decision threshold
(0.30-0.70) are selected on the 3 validation images only. The 4 test images of the fold are used
once, at the end, with the selected settings. For comparison the same model is also evaluated
with the fixed default settings (8 epochs, threshold 0.5).

Usage: python3 src/validate.py [--cfg unet_clahe] [--folds 0 1 2 3 4]
Writes results/validation/<cfg>_fold<k>.json and results/validation_selection.csv (via --summary).
"""
import argparse, copy, glob, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs
torch.set_num_threads(int(os.environ.get("NT", "2")))

N_VAL = 3
EPOCHS = 8
EPOCH_CHOICES = range(4, EPOCHS + 1)
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.05), 2)
VDIR = os.path.join(vrs.OUT, "validation")


def inner_split(train_idx, fold):
    rng = np.random.RandomState(1000 + fold)
    val = sorted(rng.choice(train_idx, N_VAL, replace=False).tolist())
    return [i for i in train_idx if i not in val], val


def dice_at(probs, gts, fovs, thr):
    return float(np.mean([vrs.metrics(p, g, f, thr)["dice"] for p, g, f in zip(probs, gts, fovs)]))


def run_one(cfg, fold, ids, imgs, gt, fov, folds, patches):
    mname = cfg.split("_")[0]
    test = folds[fold]
    train_all = [i for i in range(len(ids)) if i not in test]
    tr, val = inner_split(train_all, fold)
    assert not (set(tr) & set(val)) and not (set(tr) & set(test)) and not (set(val) & set(test))
    torch.manual_seed(vrs.SEED + fold)
    sampler = vrs.PatchSampler([imgs[i] for i in tr], [gt[i] for i in tr], [fov[i] for i in tr], vrs.SEED + fold)
    model = vrs.build(mname)
    bs, lr = 64, 2e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=EPOCHS * (patches // bs))
    grid, states, t0 = {}, {}, time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        X, Y = sampler.sample(patches); perm = torch.randperm(patches)
        for b in range(patches // bs):
            idx = perm[b * bs:(b + 1) * bs]
            opt.zero_grad(); l = vrs.loss_fn(model(X[idx]), Y[idx]); l.backward(); opt.step(); sched.step()
        if ep in EPOCH_CHOICES:
            vp = [vrs.predict(model, imgs[i], fov[i]) for i in val]
            grid[ep] = {str(t): dice_at(vp, [gt[i] for i in val], [fov[i] for i in val], t) for t in THRESHOLDS}
            states[ep] = copy.deepcopy(model.state_dict())
        print(f"[{cfg}] fold {fold} epoch {ep} ({time.time()-t0:.0f}s)", flush=True)
    best_ep, best_t = max(((e, t) for e in grid for t in grid[e]), key=lambda k: grid[k[0]][k[1]])
    out = {"cfg": cfg, "fold": fold, "train": [ids[i] for i in tr], "val": [ids[i] for i in val],
           "test": [ids[i] for i in test], "val_grid": grid, "sel_epoch": best_ep, "sel_thr": float(best_t),
           "val_dice_selected": grid[best_ep][best_t], "val_dice_default": grid[EPOCHS]["0.5"]}
    tg, tf = [gt[i] for i in test], [fov[i] for i in test]
    # final evaluation on the test images: selected settings, and fixed defaults for comparison
    model.load_state_dict(states[best_ep]); p_sel = [vrs.predict(model, imgs[i], fov[i]) for i in test]
    model.load_state_dict(states[EPOCHS]); p_def = [vrs.predict(model, imgs[i], fov[i]) for i in test]
    out["test_selected"] = [vrs.metrics(p, g, f, float(best_t)) for p, g, f in zip(p_sel, tg, tf)]
    out["test_default"] = [vrs.metrics(p, g, f, 0.5) for p, g, f in zip(p_def, tg, tf)]
    for k in ("test_selected", "test_default"):
        out[k] = [{m: float(v) for m, v in d.items()} for d in out[k]]
    json.dump(out, open(f"{VDIR}/{cfg}_fold{fold}.json", "w"), indent=1)
    print(f"[{cfg}] fold {fold} sel ep={best_ep} thr={best_t} "
          f"test dice sel={np.mean([d['dice'] for d in out['test_selected']]):.4f} "
          f"default={np.mean([d['dice'] for d in out['test_default']]):.4f}", flush=True)


def summary():
    rows = []
    for p in sorted(glob.glob(f"{VDIR}/*.json")):
        d = json.load(open(p))
        rows.append(dict(config=d["cfg"], fold=d["fold"], val_images=" ".join(d["val"]),
                         sel_epoch=d["sel_epoch"], sel_thr=d["sel_thr"],
                         val_dice_default=d["val_dice_default"], val_dice_selected=d["val_dice_selected"],
                         test_dice_default=np.mean([m["dice"] for m in d["test_default"]]),
                         test_dice_selected=np.mean([m["dice"] for m in d["test_selected"]]),
                         test_sens_selected=np.mean([m["sens"] for m in d["test_selected"]]),
                         test_prec_selected=np.mean([m["prec"] for m in d["test_selected"]])))
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(f"{vrs.OUT}/validation_selection.csv", index=False, float_format="%.4f")
    print(df.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="unet_clahe"); ap.add_argument("--folds", type=int, nargs="*", default=list(range(5)))
    ap.add_argument("--patches", type=int, default=6400); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(VDIR, exist_ok=True)
    if a.summary: summary(); sys.exit()
    ids, rgb, gt, fov = vrs.load_all()
    folds = json.load(open(f"{vrs.OUT}/folds.json"))["folds"]
    imgs = [vrs.preprocess(r, f, a.cfg.split("_")[1]) for r, f in zip(rgb, fov)]
    for k in a.folds:
        if not os.path.exists(f"{VDIR}/{a.cfg}_fold{k}.json"):
            run_one(a.cfg, k, ids, imgs, gt, fov, folds, a.patches)
