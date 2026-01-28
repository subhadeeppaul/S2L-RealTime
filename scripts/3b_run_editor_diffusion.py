import os
import sys
import argparse
import numpy as np
from PIL import Image, ImageOps, ImageFilter

import torch
import torch.nn.functional as F

# allow src imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.model import UNetSmall
from src.editor.editor_inpaint import DiffusionInpaintEditor, composite_pixels


# -------------------- LOCAL HELPERS (SCRIPT-LEVEL) --------------------

def to_pil_rgb(x: Image.Image, size=512) -> Image.Image:
    return x.convert("RGB").resize((size, size), Image.BICUBIC)

def to_pil_gray(x: Image.Image, size=512) -> Image.Image:
    return x.convert("L").resize((size, size), Image.BICUBIC)

def maybe_invert_sketch(skt: Image.Image) -> Image.Image:
    arr = np.array(skt, dtype=np.uint8)
    if arr.mean() > 127:  # white background → invert
        return ImageOps.invert(skt)
    return skt

def pil_to_torch_rgb01(pil: Image.Image) -> torch.Tensor:
    arr = np.array(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3,H,W)

def pil_to_torch_gray01(pil: Image.Image) -> torch.Tensor:
    arr = np.array(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]        # (1,H,W)

def torch_mask_dilate(mask01: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return mask01
    if mask01.ndim == 2:
        mask01 = mask01[None, ...]
    pad = k // 2
    x = mask01.unsqueeze(0)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)
    return x.squeeze(0)

def torch_mask_erode(mask01: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return mask01
    return 1.0 - torch_mask_dilate(1.0 - mask01, k)

def mask_to_pil(mask01: torch.Tensor) -> Image.Image:
    if mask01.ndim == 3:
        mask01 = mask01.squeeze(0)
    m = (mask01.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(m, mode="L")


# -------------------- LOCATOR --------------------

def load_locator(ckpt_path: str, device: str, base: int = 32) -> UNetSmall:
    model = UNetSmall(in_ch=4, base=base).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_mask(locator, img_rgb, skt_l, device, thr):
    img_t = pil_to_torch_rgb01(img_rgb).unsqueeze(0).to(device)
    skt_t = pil_to_torch_gray01(skt_l).unsqueeze(0).to(device)
    x = torch.cat([img_t, skt_t], dim=1)
    logits = locator(x)
    prob = torch.sigmoid(logits)
    mask = (prob > thr).float().squeeze(0)
    return mask, prob.squeeze(0)


# -------------------- MAIN --------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--sketch", required=True)
    ap.add_argument("--locator_ckpt", required=True)
    ap.add_argument("--out_dir", default="outputs/editor_diffusion_v1")

    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--mask_thr", type=float, default=0.5)
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--erode", type=int, default=0)

    ap.add_argument("--prompt", required=True)
    ap.add_argument("--neg", default="low quality, blurry, artifacts")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--control_scale", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use_lcm", action="store_true")

    ap.add_argument("--feather", type=float, default=6.0)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "debug"), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Device: {device}")

    # ---- Load inputs ----
    img_pil = to_pil_rgb(Image.open(args.image))
    skt_pil = maybe_invert_sketch(to_pil_gray(Image.open(args.sketch)))

    # ---- Locator ----
    print("👁️ Loading Locator...")
    locator = load_locator(args.locator_ckpt, device, args.base)

    print("👁️ Predicting mask...")
    mask_bin, _ = predict_mask(locator, img_pil, skt_pil, device, args.mask_thr)

    if args.dilate > 0:
        mask_bin = torch_mask_dilate(mask_bin, args.dilate)
    if args.erode > 0:
        mask_bin = torch_mask_erode(mask_bin, args.erode)

    mask_hard = mask_to_pil(mask_bin)
    mask_soft = mask_hard.filter(ImageFilter.GaussianBlur(args.feather))

    mask_hard.save(f"{args.out_dir}/debug/mask_hard.png")
    mask_soft.save(f"{args.out_dir}/debug/mask_soft.png")

    # ---- Editor ----
    print("🖐️ Loading Diffusion Editor...")
    editor = DiffusionInpaintEditor(device=device, use_lcm=args.use_lcm)

    print(f"🎨 Generating: {args.prompt}")
    gen = editor.generate(
        image_rgb=img_pil,
        mask_l=mask_hard,
        sketch_l=skt_pil,
        prompt=args.prompt,
        negative_prompt=args.neg,
        steps=args.steps,
        guidance=args.guidance,
        control_scale=args.control_scale,
        seed=args.seed,
    )

    gen.save(f"{args.out_dir}/debug/gen_raw.png")

    # ---- Final composite ----
    final = composite_pixels(img_pil, gen, mask_soft)
    final.save(f"{args.out_dir}/final.png")

    print("✅ Done.")
    print(f"📌 Output: {args.out_dir}/final.png")


if __name__ == "__main__":
    main()
