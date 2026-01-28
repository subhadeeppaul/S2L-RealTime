# scripts/6_demo_textfree_maskfree.py
"""
ECCV DEMO ENTRYPOINT (text-free, mask-free user, sketch-only)

Usage:
python scripts/6_demo_textfree_maskfree.py \
  --image path/to/img.png \
  --sketch path/to/sketch.png \
  --locator_ckpt path/to/ckpt.pt \
  --out_dir outputs/demo1 \
  --use_lcm --steps 4 --guidance 1.5
"""
import os
import argparse
import torch
from PIL import Image
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.model import UNetSmall
from src.editor.latent_lock_editor import (
    to_pil_rgb, to_pil_gray, maybe_invert_sketch,
    pil_to_torch_rgb01, pil_to_torch_gray01,
    torch_mask_dilate, torch_mask_erode, mask_to_pil,
    LatentLockEditor
)

@torch.no_grad()
def load_locator(ckpt_path: str, device: str, base: int = 32) -> UNetSmall:
    model = UNetSmall(in_ch=4, base=base).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

@torch.no_grad()
def predict_mask(locator: UNetSmall, img_rgb: Image.Image, skt_l: Image.Image, device: str, thr: float):
    img_t = pil_to_torch_rgb01(img_rgb).unsqueeze(0).to(device)
    skt_t = pil_to_torch_gray01(skt_l).unsqueeze(0).to(device)
    x = torch.cat([img_t, skt_t], dim=1)
    prob = torch.sigmoid(locator(x)).squeeze(0)  # (1,512,512)
    mask = (prob > thr).float()
    return mask, prob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--sketch", required=True)
    ap.add_argument("--locator_ckpt", required=True)
    ap.add_argument("--out_dir", default="outputs/eccv_demo")

    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--mask_thr", type=float, default=0.5)
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--erode", type=int, default=0)

    ap.add_argument("--use_lcm", action="store_true")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--strength", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--mask_dilate_latent", type=int, default=3)
    ap.add_argument("--lock_strength", type=float, default=1.0)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = to_pil_rgb(Image.open(args.image), 512)
    skt = to_pil_gray(Image.open(args.sketch), 512)
    skt = maybe_invert_sketch(skt)

    locator = load_locator(args.locator_ckpt, device=device, base=args.base)
    mask, _ = predict_mask(locator, img, skt, device=device, thr=args.mask_thr)

    if args.dilate > 0:
        mask = torch_mask_dilate(mask, args.dilate)
    if args.erode > 0:
        mask = torch_mask_erode(mask, args.erode)

    editor = LatentLockEditor(device=device, use_lcm=args.use_lcm)

    out = editor.edit(
        image_rgb_512=img,
        sketch_l_512=skt,
        mask01_512=mask,
        steps=args.steps,
        guidance=args.guidance,
        control_scale=args.control_scale,
        strength=args.strength,
        seed=args.seed,
        mask_dilate_latent=args.mask_dilate_latent,
        lock_strength=args.lock_strength,
    )

    # Save outputs
    img.save(os.path.join(args.out_dir, "input_image.png"))
    skt.save(os.path.join(args.out_dir, "input_sketch.png"))
    mask_to_pil(mask).save(os.path.join(args.out_dir, "pred_mask.png"))
    out.save(os.path.join(args.out_dir, "output.png"))

    print("✅ ECCV demo saved:")
    print(args.out_dir)

if __name__ == "__main__":
    main()
