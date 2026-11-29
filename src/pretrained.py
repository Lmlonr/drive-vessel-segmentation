"""Pretrained encoders in a common U-Net framework (segmentation_models_pytorch + timm).

Only the ENCODER is pretrained (ImageNet-1k classification weights); the decoder and the
segmentation head are randomly initialised. The whole network is fine-tuned.

Encoders: ResNet-18, MobileNetV2 (1.0), EfficientNet-B0. The timm ImageNet weight files are
expected in ./weights/ (see README for the download links), because the training machine had
no access to the Hugging Face hub.

Channel adaptation: the encoders expect a 3-channel image with ImageNet normalisation
(per-channel mean ~0, std ~1). Our input is the raw green channel z-scored inside the FOV
(mean 0, std 1), which has the same scale; it is replicated to 3 channels inside the model.

Same splits, training budget, loss, selection metric and stopping rule as the baseline
(src/baseline.py). encoder_depth=4 (16x down-sampling) so that 48 x 48 patches fit.

  python3 src/pretrained.py train --enc resnet18 --fold 0
  python3 src/pretrained.py summary
"""
import argparse, glob, json, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs, baseline
torch.set_num_threads(int(os.environ.get("NT", "2")))

WDIR = os.path.join(vrs.ROOT, "weights")
ENCODERS = {  # name -> (timm model name, weight file, display name)
    "resnet18": ("resnet18", "resnet18_a1_0-d63eafa0.pth", "ResNet-18"),
    "mobilenetv2": ("mobilenetv2_100", "mobilenetv2_100_ra-b33bc2c4.pth", "MobileNetV2"),
    "efficientnet_b0": ("efficientnet_b0", "efficientnet_b0_ra-3dd342df.pth", "EfficientNet-B0"),
}
PDIR = os.path.join(vrs.OUT, "pretrained")


class GreenToRGB(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x):                      # (B,1,H,W) -> (B,3,H,W)
        return self.net(x.repeat(1, 3, 1, 1))


def build(enc, pretrained=True):
    import segmentation_models_pytorch as smp
    tname, wfile, _ = ENCODERS[enc]
    net = smp.Unet("tu-" + tname, encoder_weights=None, encoder_depth=4,
                   decoder_channels=(128, 64, 32, 16), in_channels=3, classes=1)
    if pretrained:
        sd = torch.load(os.path.join(WDIR, wfile), map_location="cpu")
        r = net.encoder.model.load_state_dict(sd, strict=False)
        assert not r.missing_keys, f"encoder weights not fully loaded: {r.missing_keys[:5]}"
    return GreenToRGB(net)


def summary():
    import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = []
    def add(name, disp, files, params, pre):
        H = [json.load(open(p)) for p in sorted(files)]
        if not H: return
        d = [np.mean([m["dice"] for m in h["test"]]) for h in H]
        s = [np.mean([m["sens"] for m in h["test"]]) for h in H]
        pr = [np.mean([m["prec"] for m in h["test"]]) for h in H]
        rows.append(dict(model=disp, pretrained=pre, params=params, folds=len(H),
                         best_epoch=np.mean([h["best_epoch"] for h in H]), val_dice=np.mean([h["best_val_dice"] for h in H]),
                         test_dice=np.mean(d), test_dice_std=np.std(d), test_sens=np.mean(s), test_prec=np.mean(pr),
                         per_fold_dice=" ".join(f"{x:.4f}" for x in d), time_min=np.mean([h["history"][-1]["time_s"] for h in H]) / 60))
    add("unet_raw", "U-Net from scratch (baseline)", glob.glob(f"{baseline.BDIR}/history_fold*.json"),
        sum(p.numel() for p in vrs.build("unet").parameters()), "no")
    for enc, (_, _, disp) in ENCODERS.items():
        add(enc, f"U-Net + {disp} encoder", glob.glob(f"{PDIR}/{enc}_history_fold*.json"),
            sum(p.numel() for p in build(enc, pretrained=False).parameters()), "encoder (ImageNet)")
    df = pd.DataFrame(rows); df.to_csv(f"{PDIR}/comparison.csv", index=False, float_format="%.4f"); print(df.to_string())
    # validation-Dice curves (full images), mean over folds
    fig, ax = plt.subplots(figsize=(6.5, 3.8)); ep = np.arange(1, 9)
    for (name, pat), col in zip([("Baseline (scratch)", f"{baseline.BDIR}/history_fold*.json")] +
                                [(ENCODERS[e][2], f"{PDIR}/{e}_history_fold*.json") for e in ENCODERS],
                                ["#444444", "#3b6ea8", "#c0504d", "#5a9e5a"]):
        H = [json.load(open(p)) for p in sorted(glob.glob(pat))]
        if not H: continue
        ax.plot(ep, np.mean([[e["val_dice_image"] for e in h["history"]] for h in H], 0), color=col, lw=2, label=name)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Dice (full images)"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); plt.tight_layout()
    plt.savefig(os.path.join(vrs.ROOT, "figures", "fig6_pretrained_val_curves.png"), dpi=110); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--enc", default="resnet18")
    ap.add_argument("--fold", type=int, default=0); a = ap.parse_args()
    if a.cmd == "summary": summary()
    else:
        os.makedirs(PDIR, exist_ok=True)
        baseline.train_fold(a.fold, name=a.enc, builder=lambda: build(a.enc), outdir=PDIR)
