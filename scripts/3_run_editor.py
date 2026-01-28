# scripts/3_run_editor.py
import os
import sys
import argparse
import time
import torch
import numpy as np
from PIL import Image
from torchvision.utils import save_image
import torch.nn.functional as F

# progress bar
from tqdm import tqdm

# allow src imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.model import UNetSmall


# -------------------- IO UTILS --------------------
def load_rgb01(path):
    """RGB -> (3,H,W) float in [0,1]"""
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)

def load_gray01(path):
    """L -> (1,H,W) float in [0,1]"""
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]

def ensure_dirs(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for d in ["masks_raw", "masks_clean", "viz"]:
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)

# -------------------- MASK POSTPROC --------------------
def _max_pool(x, k):
    pad = k // 2
    return F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)

def morph_close(mask01: torch.Tensor, k: int = 5) -> torch.Tensor:
    """
    mask01: (1,1,H,W) float {0,1}
    close = dilate then erode
    """
    if k <= 1:
        return mask01
    dil = _max_pool(mask01, k)
    ero = -_max_pool(-dil, k)
    return ero

def keep_largest_component(mask01: torch.Tensor) -> torch.Tensor:
    """
    Keep only the largest connected component.
    Implemented on CPU with a simple BFS (no cv2 dependency).
    mask01: (H,W) uint8 {0,1} or float
    """
    m = (mask01 > 0.5).to(torch.uint8).cpu().numpy()
    H, W = m.shape
    visited = np.zeros_like(m, dtype=np.uint8)

    best_size = 0
    best_coords = None

    # 4-neighborhood
    nbrs = [(-1,0),(1,0),(0,-1),(0,1)]

    for y in range(H):
        for x in range(W):
            if m[y, x] == 1 and visited[y, x] == 0:
                # BFS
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

def postprocess_mask(mask_prob: torch.Tensor,
                     thr: float = 0.5,
                     close_k: int = 7,
                     keep_largest: bool = True,
                     min_area_frac: float = 0.002) -> torch.Tensor:
    """
    mask_prob: (1,1,H,W) float in [0,1]
    Returns: cleaned binary mask (1,1,H,W) float {0,1}
    """
    binm = (mask_prob > thr).float()

    # close small gaps (helps region become compact)
    if close_k and close_k > 1:
        binm = morph_close(binm, k=close_k)

    # remove tiny specks by area threshold
    H, W = binm.shape[-2], binm.shape[-1]
    area = binm.mean().item()
    if area < min_area_frac:
        # too small => keep as-is (avoid deleting everything)
        pass

    # keep largest connected component (kills long stroke arms in most cases)
    if keep_largest:
        largest = keep_largest_component(binm.squeeze(0).squeeze(0))  # (H,W)
        binm = largest[None, None, :, :]

    # final hard
    binm = (binm > 0.5).float()
    return binm


def main():
    ap = argparse.ArgumentParser()

    # inputs
    ap.add_argument("--image_dir", type=str, required=True)
    ap.add_argument("--sketch_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)

    # outputs
    ap.add_argument("--out_dir", type=str, default="outputs/locator_infer")

    # model
    ap.add_argument("--base", type=int, default=32)

    # speed / sanity
    ap.add_argument("--max_images", type=int, default=0,
                    help="If >0, process only first N images (fast sanity check).")
    ap.add_argument("--log_every", type=int, default=50)

    # mask threshold + postproc
    ap.add_argument("--mask_thr", type=float, default=0.5)
    ap.add_argument("--close_k", type=int, default=7)
    ap.add_argument("--no_keep_largest", action="store_true")
    ap.add_argument("--min_area_frac", type=float, default=0.002)

    args = ap.parse_args()

    # setup output dirs
    ensure_dirs(args.out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    # checkpoint existence
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    # load model
    model = UNetSmall(in_ch=4, base=args.base)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print("✅ Locator loaded")

    # gather files
    files = sorted([f for f in os.listdir(args.image_dir)
                    if f.lower().endswith((".png", ".jpg", ".jpeg"))])

    if args.max_images and args.max_images > 0:
        files = files[:args.max_images]

    if len(files) == 0:
        raise RuntimeError(f"No images found in {args.image_dir}")

    t0 = time.time()
    n_done = 0

    pbar = tqdm(files, desc="Locator inference", unit="img")
    for fname in pbar:
        img_path = os.path.join(args.image_dir, fname)
        skt_path = os.path.join(args.sketch_dir, fname)
        if not os.path.exists(skt_path):
            continue

        # load CPU
        img = load_rgb01(img_path)      # (3,H,W)
        skt = load_gray01(skt_path)     # (1,H,W)

        # input GPU
        x = torch.cat([img, skt], dim=0).unsqueeze(0).to(device)  # (1,4,H,W)

        with torch.no_grad():
            logits = model(x)
            prob = torch.sigmoid(logits)  # (1,1,H,W)

        # raw binary (for debugging)
        mask_raw = (prob > args.mask_thr).float()

        # cleaned mask (for actual use)
        mask_clean = postprocess_mask(
            mask_prob=prob,
            thr=args.mask_thr,
            close_k=args.close_k,
            keep_largest=(not args.no_keep_largest),
            min_area_frac=args.min_area_frac,
        )

        # save masks
        save_image(mask_raw.squeeze(0).cpu(),   os.path.join(args.out_dir, "masks_raw", fname))
        save_image(mask_clean.squeeze(0).cpu(), os.path.join(args.out_dir, "masks_clean", fname))

        # viz strip: [img | sketch | raw | clean]
        img_cpu = img.cpu()
        skt_cpu = skt.cpu().repeat(3, 1, 1)
        raw_vis = mask_raw.squeeze(0).cpu().squeeze(0).repeat(3, 1, 1)
        cln_vis = mask_clean.squeeze(0).cpu().squeeze(0).repeat(3, 1, 1)

        viz = torch.cat([img_cpu, skt_cpu, raw_vis, cln_vis], dim=2)
        save_image(viz, os.path.join(args.out_dir, "viz", fname))

        n_done += 1
        if args.log_every > 0 and (n_done % args.log_every == 0):
            area_raw = float(mask_raw.mean().item() * 100.0)
            area_cln = float(mask_clean.mean().item() * 100.0)
            elapsed = time.time() - t0
            ips = n_done / max(elapsed, 1e-6)
            pbar.set_postfix({
                "area_raw%": f"{area_raw:.2f}",
                "area_cln%": f"{area_cln:.2f}",
                "img/s": f"{ips:.2f}"
            })

    print("🎉 Locator inference complete")
    print(f"📌 Raw masks   : {args.out_dir}/masks_raw")
    print(f"📌 Clean masks : {args.out_dir}/masks_clean")
    print(f"📌 Viz strips  : {args.out_dir}/viz")


if __name__ == "__main__":
    main()
