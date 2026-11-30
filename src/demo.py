"""Demo: load a saved model and segment the vessels of an unseen fundus image.

  python3 src/demo.py --image data/test/images/01_test.tif --fov data/test/mask/01_test_mask.gif
  python3 src/demo.py --image my_fundus.png                         # FOV estimated automatically
  python3 src/demo.py --image ... --model unet                      # small scratch U-Net instead

Default model: the final model, U-Net + EfficientNet-B0 (fully fine-tuned), file
models/final_efficientnet_b0.pt. Option --model unet uses models/unet_scratch.pt.
Output: <out>_overlay.png (predicted vessels in green over the image), <out>_mask.png
(binary mask) and <out>_panel.png (image | probability | overlay). Runs on CPU.
"""
import argparse, os, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrs

ROOT = vrs.ROOT
MODELS = {"efficientnet_b0": os.path.join(ROOT, "models", "final_efficientnet_b0.pt"),
          "unet": os.path.join(ROOT, "models", "unet_scratch.pt")}


def load_model(name):
    if name == "unet":
        m = vrs.build("unet")
    else:
        import pretrained
        m = pretrained.build(name, pretrained=False)          # architecture only; weights come from the checkpoint
    ck = torch.load(MODELS[name], map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck


def estimate_fov(rgb):
    """Field of view = pixels clearly brighter than the black border (red channel), cleaned up."""
    from scipy import ndimage as ndi
    f = rgb[..., 0] > 20
    f = ndi.binary_opening(f, iterations=3); f = ndi.binary_fill_holes(f)
    lab, n = ndi.label(f)
    if n > 1: f = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndi.binary_erosion(f, iterations=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True); ap.add_argument("--fov", default=None)
    ap.add_argument("--model", default="efficientnet_b0", choices=list(MODELS)); ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="output prefix (default: demo_output/<image name>)")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    img = Image.open(a.image).convert("RGB"); size0 = img.size
    if img.size != (565, 584):   # the models were trained on DRIVE resolution
        print(f"note: resizing {img.size} -> (565, 584) (bilinear); the mask is resized back with nearest neighbour")
        img = img.resize((565, 584), Image.BILINEAR)
    rgb = np.array(img)
    fov = (np.array(Image.open(a.fov).convert("L").resize((565, 584), Image.NEAREST)) > 0) if a.fov else estimate_fov(rgb)
    model, ck = load_model(a.model)
    x = vrs.preprocess(rgb, fov, "raw")                      # same preprocessing as in training
    t = time.perf_counter(); prob = vrs.predict(model, x, fov); dt = time.perf_counter() - t
    prob[~fov] = 0; mask = prob > a.threshold
    out = a.out or os.path.join(ROOT, "demo_output", os.path.splitext(os.path.basename(a.image))[0])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    ov = rgb.copy(); ov[mask] = (0.35 * ov[mask] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
    m_img = Image.fromarray((mask * 255).astype(np.uint8)); o_img = Image.fromarray(ov)
    if size0 != (565, 584):
        m_img = m_img.resize(size0, Image.NEAREST); o_img = o_img.resize(size0, Image.BILINEAR)
    m_img.save(out + "_mask.png"); o_img.save(out + "_overlay.png")
    p_img = np.repeat((prob * 255).astype(np.uint8)[..., None], 3, 2)
    Image.fromarray(np.concatenate([rgb, p_img, ov], 1)).save(out + "_panel.png")
    print(f"model: {a.model} (checkpoint epoch {ck.get('epoch')}, validation Dice {ck.get('val_dice', float('nan')):.4f})")
    print(f"inference: {dt:.2f} s on CPU; vessel pixels: {100 * mask[fov].mean():.1f}% of the FOV")
    print(f"saved: {out}_overlay.png, {out}_mask.png, {out}_panel.png")


if __name__ == "__main__":
    main()
