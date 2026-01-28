# scripts/3c_run_editor_latentlock.py
import os
import sys
import argparse
import time
import json
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

# allow src imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.model import UNetSmall
from src.editor.latent_lock_editor import (
    to_pil_rgb, to_pil_gray, maybe_invert_sketch,
    pil_to_torch_rgb01, pil_to_torch_gray01,
    torch_mask_dilate, torch_mask_erode, mask_to_pil,
    LatentLockEditor
)

# -------------------- mask postproc (same spirit as 3_run_editor.py) --------------------
def _max_pool(x, k):
    pad = k // 2
    return F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)

def morph_close(mask01: torch.Tensor, k: int = 7) -> torch.Tensor:
    """mask01: (1,1,H,W) float {0,1}"""
    if k <= 1:
        return mask01
    dil = _max_pool(mask01, k)
    ero = -_max_pool(-dil, k)
    return ero

def keep_largest_component(mask01_hw: torch.Tensor) -> torch.Tensor:
    """
    Keep largest connected component (4-neigh).
    mask01_hw: (H,W) float/uint8
    returns: (H,W) float {0,1}
    """
    m = (mask01_hw > 0.5).to(torch.uint8).cpu().numpy()
    H, W = m.shape
    visited = np.zeros_like(m, dtype=np.uint8)
    best_size = 0
    best_coords = None
    nbrs = [(-1,0),(1,0),(0,-1),(0,1)]

    for y in range(H):
        for x in range(W):
            if m[y, x] == 1 and visited[y, x] == 0:
                q = [(y, x)]
                visited[y, x] = 1
                coords = [(y, x)]
                while q:
                    cy, cx = q.pop()
                    for dy, dx in nbrs:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            if m[ny, nx] == 1 and visited[ny, nx] == 0:
                                visited[ny, nx] = 1
                                q.append((ny, nx))
                                coords.append((ny, nx))
                if len(coords) > best_size:
                    best_size = len(coords)
                    best_coords = coords

    out = np.zeros_like(m, dtype=np.uint8)
    if best_coords is not None:
        for (y, x) in best_coords:
            out[y, x] = 1
    return torch.from_numpy(out).float()

def postprocess_mask_from_prob(mask_prob_1hw: torch.Tensor,
                               thr: float,
                               close_k: int,
                               keep_largest: bool,
                               min_area_frac: float) -> torch.Tensor:
    """
    mask_prob_1hw: (1,H,W) float in [0,1]
    returns: mask_clean_1hw float {0,1}
    """
    binm = (mask_prob_1hw > thr).float()  # (1,H,W)
    binm4 = binm.unsqueeze(0)             # (1,1,H,W)

    if close_k and close_k > 1:
        binm4 = morph_close(binm4, k=close_k)

    # if extremely small, avoid deleting everything
    H, W = binm4.shape[-2], binm4.shape[-1]
    area = float(binm4.mean().item())
    if area < min_area_frac:
        # keep as-is (still bin)
        pass

    if keep_largest:
        hw = keep_largest_component(binm4.squeeze(0).squeeze(0))  # (H,W)
        binm4 = hw[None, None, :, :]

    binm4 = (binm4 > 0.5).float()
    return binm4.squeeze(0)  # (1,H,W)

# -------------------- locator --------------------
@torch.no_grad()
def load_locator(ckpt_path: str, device: str, base: int = 32) -> UNetSmall:
    model = UNetSmall(in_ch=4, base=base).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

@torch.no_grad()
def predict_mask_prob(locator: UNetSmall, img_rgb: Image.Image, skt_l: Image.Image, device: str):
    img_t = pil_to_torch_rgb01(img_rgb).unsqueeze(0).to(device)  # (1,3,512,512)
    skt_t = pil_to_torch_gray01(skt_l).unsqueeze(0).to(device)   # (1,1,512,512)
    x = torch.cat([img_t, skt_t], dim=1)
    prob = torch.sigmoid(locator(x)).squeeze(0)                  # (1,512,512)
    return prob

def save_run_json(out_dir: str, payload: dict):
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(payload, f, indent=2)

def main():
    ap = argparse.ArgumentParser()

    # REQUIRED inputs (ECCV interface)
    ap.add_argument("--image", required=True)
    ap.add_argument("--sketch", required=True)
    ap.add_argument("--locator_ckpt", required=True)

    ap.add_argument("--out_dir", default="outputs/editor_latentlock_textfree")

    # locator + postproc
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--mask_thr", type=float, default=0.5)
    ap.add_argument("--close_k", type=int, default=7)
    ap.add_argument("--no_keep_largest", action="store_true")
    ap.add_argument("--min_area_frac", type=float, default=0.002)

    # optional additional shape ops (after cleaning)
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--erode", type=int, default=0)

    # editor (TEXT-FREE)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--strength", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use_lcm", action="store_true")

    # latent lock
    ap.add_argument("--mask_dilate_latent", type=int, default=3)
    ap.add_argument("--lock_strength", type=float, default=1.0)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "debug"), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Device: {device}")
    print("✅ TEXT-FREE + MASK-FREE(user) pipeline")
    if args.use_lcm:
        print("⚡ LCM enabled (real-time mode)")

    # load + normalize inputs
    img = to_pil_rgb(Image.open(args.image), size=512)
    skt = to_pil_gray(Image.open(args.sketch), size=512)
    skt = maybe_invert_sketch(skt)

    t_start = time.time()

    # locator
    print("👁️ Loading Locator...")
    locator = load_locator(args.locator_ckpt, device=device, base=args.base)
    print("✅ Locator loaded.")

    print("👁️ Predicting mask prob...")
    t_loc0 = time.time()
    mask_prob = predict_mask_prob(locator, img, skt, device=device)  # (1,512,512)
    t_loc1 = time.time()

    # raw bin mask for debugging
    mask_raw = (mask_prob > args.mask_thr).float()  # (1,512,512)

    # cleaned mask (critical)
    mask_clean = postprocess_mask_from_prob(
        mask_prob_1hw=mask_prob,
        thr=args.mask_thr,
        close_k=args.close_k,
        keep_largest=(not args.no_keep_largest),
        min_area_frac=args.min_area_frac,
    )  # (1,512,512)

    # optional dilate/erode on cleaned mask (editor-friendly)
    if args.dilate > 0:
        mask_clean = torch_mask_dilate(mask_clean, args.dilate)
    if args.erode > 0:
        mask_clean = torch_mask_erode(mask_clean, args.erode)

    # stats
    area_raw = float(mask_raw.mean().item() * 100.0)
    area_clean = float(mask_clean.mean().item() * 100.0)
    print(f"🧾 Mask area raw  : {area_raw:.2f}%")
    print(f"🧾 Mask area clean: {area_clean:.2f}%")

    # save debug masks
    mask_raw_pil = mask_to_pil(mask_raw)
    mask_hard = mask_to_pil(mask_clean)
    mask_soft = mask_hard.filter(ImageFilter.GaussianBlur(radius=6.0))

    img.save(os.path.join(args.out_dir, "debug", "image_512.png"))
    skt.save(os.path.join(args.out_dir, "debug", "sketch_used.png"))
    mask_raw_pil.save(os.path.join(args.out_dir, "debug", "mask_raw.png"))
    mask_hard.save(os.path.join(args.out_dir, "debug", "mask_clean.png"))
    mask_soft.save(os.path.join(args.out_dir, "debug", "mask_soft.png"))

    # editor
    print("🖐️ Loading LatentLockEditor...")
    editor = LatentLockEditor(device=device, use_lcm=args.use_lcm)
    print("✅ Editor loaded.")

    print("🎨 Running edit...")
    t_ed0 = time.time()
    out = editor.edit(
        image_rgb_512=img,
        sketch_l_512=skt,
        mask01_512=mask_clean,   # IMPORTANT: cleaned mask
        steps=args.steps,
        guidance=args.guidance,
        control_scale=args.control_scale,
        strength=args.strength,
        seed=args.seed,
        mask_dilate_latent=args.mask_dilate_latent,
        lock_strength=args.lock_strength,
    )
    t_ed1 = time.time()

    out.save(os.path.join(args.out_dir, "final.png"))

    # viz strip: [orig | sketch | rawmask | cleanmask | final]
    viz = Image.new("RGB", (512 * 5, 512))
    viz.paste(img.convert("RGB"), (0, 0))
    viz.paste(skt.convert("RGB"), (512, 0))
    viz.paste(mask_raw_pil.convert("RGB"), (1024, 0))
    viz.paste(mask_hard.convert("RGB"), (1536, 0))
    viz.paste(out.convert("RGB"), (2048, 0))
    viz.save(os.path.join(args.out_dir, "viz_strip.png"))

    t_total = time.time() - t_start
    loc_time = t_loc1 - t_loc0
    ed_time = t_ed1 - t_ed0

    print("✅ Done.")
    print(f"⏱️ Locator time : {loc_time:.3f}s")
    print(f"⏱️ Editor time  : {ed_time:.3f}s")
    print(f"⏱️ Total time   : {t_total:.3f}s")
    print(f"📌 {args.out_dir}/final.png")
    print(f"📌 {args.out_dir}/viz_strip.png")
    print(f"📌 {args.out_dir}/debug/*")

    # save run metadata for reproducibility
    run_payload = {
        "args": vars(args),
        "device": device,
        "timings_sec": {
            "locator": loc_time,
            "editor": ed_time,
            "total": t_total
        },
        "mask_area_percent": {
            "raw": area_raw,
            "clean": area_clean
        }
    }
    save_run_json(args.out_dir, run_payload)

if __name__ == "__main__":
    main()
