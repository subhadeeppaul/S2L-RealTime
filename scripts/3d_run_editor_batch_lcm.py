# scripts/3d_run_editor_batch_lcm.py
import os
import sys
import time
import csv
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from tqdm import tqdm

# allow src imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.model import UNetSmall
from src.editor.latent_lock_editor import (
    to_pil_rgb, to_pil_gray, maybe_invert_sketch,
    pil_to_torch_rgb01, pil_to_torch_gray01,
    torch_mask_dilate, torch_mask_erode, mask_to_pil,
    LatentLockEditor
)

# ---------------- Locator utils ----------------
@torch.no_grad()
def load_locator(ckpt_path: str, device: str, base: int):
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
    prob = torch.sigmoid(locator(x)).squeeze(0)
    mask = (prob > thr).float()
    return mask, prob

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser("Batch TEXT-FREE LCM Editor")

    # input dirs
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--sketch_dir", required=True)
    ap.add_argument("--locator_ckpt", required=True)

    # output
    ap.add_argument("--out_dir", default="outputs/pipeline_lcm_batch")

    # limits
    ap.add_argument("--max_images", type=int, default=100)

    # locator postproc
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--mask_thr", type=float, default=0.5)
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--erode", type=int, default=0)

    # editor (LCM)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--control_scale", type=float, default=1.0)
    ap.add_argument("--strength", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask_dilate_latent", type=int, default=3)
    ap.add_argument("--lock_strength", type=float, default=1.0)

    args = ap.parse_args()

    # ---------------- setup ----------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Device: {device}")
    print("⚡ LCM batch mode (steady-state timing)")

    out_dir = Path(args.out_dir)
    (out_dir / "final").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "viz").mkdir(parents=True, exist_ok=True)

    # ---------------- load models ONCE ----------------
    print("👁️ Loading Locator...")
    locator = load_locator(args.locator_ckpt, device, args.base)
    print("✅ Locator loaded")

    print("🖐️ Loading LatentLockEditor + LCM...")
    editor = LatentLockEditor(device=device, use_lcm=True)
    print("✅ Editor loaded")

    # ---------------- data list ----------------
    images = sorted(os.listdir(args.image_dir))[: args.max_images]

    timings = []

    # ---------------- batch loop ----------------
    pbar = tqdm(images, desc="LCM batch edit", ncols=100)

    for fname in pbar:
        img_path = Path(args.image_dir) / fname
        skt_path = Path(args.sketch_dir) / fname

        if not skt_path.exists():
            continue

        img = to_pil_rgb(Image.open(img_path), 512)
        skt = to_pil_gray(Image.open(skt_path), 512)
        skt = maybe_invert_sketch(skt)

        # ---------- locator ----------
        t0 = time.time()
        mask, _ = predict_mask(locator, img, skt, device, args.mask_thr)

        if args.dilate > 0:
            mask = torch_mask_dilate(mask, args.dilate)
        if args.erode > 0:
            mask = torch_mask_erode(mask, args.erode)

        mask_time = time.time() - t0

        # ---------- editor ----------
        t1 = time.time()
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
        edit_time = time.time() - t1

        total_time = mask_time + edit_time

        # ---------- save ----------
        mask_pil = mask_to_pil(mask)
        mask_soft = mask_pil.filter(ImageFilter.GaussianBlur(radius=6))

        out.save(out_dir / "final" / fname)
        mask_pil.save(out_dir / "masks" / fname)

        viz = Image.new("RGB", (512 * 4, 512))
        viz.paste(img, (0, 0))
        viz.paste(skt.convert("RGB"), (512, 0))
        viz.paste(mask_pil.convert("RGB"), (1024, 0))
        viz.paste(out, (1536, 0))
        viz.save(out_dir / "viz" / fname)

        timings.append({
            "file": fname,
            "locator_time": round(mask_time, 4),
            "editor_time": round(edit_time, 4),
            "total_time": round(total_time, 4),
        })

        pbar.set_postfix(
            t_edit=f"{edit_time:.2f}s",
            t_total=f"{total_time:.2f}s"
        )

    # ---------------- save timing CSV ----------------
    csv_path = out_dir / "timing.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "locator_time", "editor_time", "total_time"]
        )
        writer.writeheader()
        writer.writerows(timings)

    # ---------------- summary ----------------
    avg_edit = sum(x["editor_time"] for x in timings) / len(timings)
    avg_total = sum(x["total_time"] for x in timings) / len(timings)

    print("\n📊 STEADY-STATE PERFORMANCE")
    print(f"Avg editor time : {avg_edit:.3f}s")
    print(f"Avg total time  : {avg_total:.3f}s")
    print(f"Results saved to: {out_dir}")

if __name__ == "__main__":
    main()
