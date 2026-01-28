# scripts/5_eval_background_drift.py
import os
import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import lpips
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from tqdm import tqdm

# -------------------------------------------------
# Utils
# -------------------------------------------------
def load_rgb01(p):
    return np.array(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0

def load_mask01(p):
    m = np.array(Image.open(p).convert("L"), dtype=np.float32) / 255.0
    return (m > 0.5).astype(np.float32)

def dilate(mask, k):
    if k <= 0:
        return mask
    t = torch.from_numpy(mask)[None, None]
    pad = k // 2
    t = F.max_pool2d(t, kernel_size=k, stride=1, padding=pad)
    return t[0, 0].cpu().numpy()

def erode(mask, k):
    if k <= 0:
        return mask
    inv = 1.0 - mask
    inv = dilate(inv, k)
    return 1.0 - inv

def resize_mask_to(mask, H, W):
    """
    Enforce exact spatial alignment with image.
    Nearest-neighbor to preserve topology.
    """
    if mask.shape[0] == H and mask.shape[1] == W:
        return mask
    return (
        np.array(
            Image.fromarray((mask * 255).astype(np.uint8))
            .resize((W, H), Image.NEAREST),
            dtype=np.float32,
        )
        / 255.0
    )

# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    ap = argparse.ArgumentParser("ECCV-correct background drift evaluation")

    ap.add_argument("--orig_dir", required=True)
    ap.add_argument("--edit_dir", required=True)
    ap.add_argument("--mask_dir", required=True)

    # MUST match editor settings
    ap.add_argument("--latent_dilate", type=int, default=3)
    ap.add_argument("--lock_erode", type=int, default=2)

    ap.add_argument("--max_images", type=int, default=200)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = lpips.LPIPS(net="alex").to(device)

    lpips_vals, ssim_vals, psnr_vals, l2_vals = [], [], [], []

    files = sorted(os.listdir(args.orig_dir))[: args.max_images]

    for fname in tqdm(files, desc="Drift eval", ncols=100):
        p_orig = os.path.join(args.orig_dir, fname)
        p_edit = os.path.join(args.edit_dir, fname)
        p_mask = os.path.join(args.mask_dir, fname)

        if not (os.path.exists(p_edit) and os.path.exists(p_mask)):
            continue

        # ---------------- load ----------------
        orig = load_rgb01(p_orig)
        edit = load_rgb01(p_edit)
        mask = load_mask01(p_mask)

        H, W = orig.shape[:2]

        # ---------------- reconstruct LOCKED background ----------------
        mask_d = dilate(mask, args.latent_dilate)
        lock = 1.0 - mask_d
        lock = erode(lock, args.lock_erode)

        # enforce exact spatial match
        lock = resize_mask_to(lock, H, W)

        valid = lock > 0.5
        if valid.sum() < 1000:
            continue

        # ---------------- L2 ----------------
        diff = (orig - edit)[valid]
        l2_vals.append(np.mean(diff ** 2))

        # ---------------- PSNR ----------------
        psnr_vals.append(
            psnr(orig[valid], edit[valid], data_range=1.0)
        )

        # ---------------- SSIM ----------------
        lock3 = lock[..., None]
        ssim_vals.append(
            ssim(
                orig * lock3,
                edit * lock3,
                channel_axis=2,
                data_range=1.0
            )
        )

        # ---------------- LPIPS (masked, aligned) ----------------
        o = torch.from_numpy(orig).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        e = torch.from_numpy(edit).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        m = torch.from_numpy(lock).unsqueeze(0).unsqueeze(0).to(device)

        lp = loss_fn(o * m, e * m)
        lpips_vals.append(lp.item())

    # ---------------- report ----------------
    print("\n📊 BACKGROUND DRIFT (LOCKED REGION ONLY)")
    print("--------------------------------------")
    print(f"LPIPS ↓ : {np.mean(lpips_vals):.5f}")
    print(f"SSIM  ↑ : {np.mean(ssim_vals):.5f}")
    print(f"PSNR  ↑ : {np.mean(psnr_vals):.2f}")
    print(f"L2    ↓ : {np.mean(l2_vals):.6f}")

if __name__ == "__main__":
    main()
