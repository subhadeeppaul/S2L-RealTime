import os
import sys
import argparse
import torch
import numpy as np
from PIL import Image
from torchvision.utils import save_image

# allow src imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.model import UNetSmall


# -------------------- UTILS --------------------
def load_rgb01(path):
    """
    Load RGB image → float tensor in [0,1]
    Output: (3,H,W)
    """
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)

def load_gray01(path):
    """
    Load grayscale image → float tensor in [0,1]
    Output: (1,H,W)
    """
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]
# -----------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", type=str, required=True)
    ap.add_argument("--sketch_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="outputs/editor_v1")
    ap.add_argument("--base", type=int, default=32)
    args = ap.parse_args()

    # ---------------- SETUP OUTPUT ----------------
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "masks"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "viz"), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    # ---------------- LOAD MODEL -----------------
    model = UNetSmall(in_ch=4, base=args.base)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"])

    model.to(device)
    model.eval()

    print("✅ Loaded frozen Locator model")

    # ---------------- RUN INFERENCE --------------
    files = sorted(os.listdir(args.image_dir))

    for fname in files:
        img_path = os.path.join(args.image_dir, fname)
        skt_path = os.path.join(args.sketch_dir, fname)

        # Skip if sketch missing
        if not os.path.exists(skt_path):
            continue

        # -------- Load inputs (CPU) --------
        img = load_rgb01(img_path)      # (3,H,W)
        skt = load_gray01(skt_path)     # (1,H,W)

        # -------- Prepare model input (GPU) --------
        x = torch.cat([img, skt], dim=0).unsqueeze(0).to(device)  # (1,4,H,W)

        # -------- Inference --------
        with torch.no_grad():
            logits = model(x)
            prob = torch.sigmoid(logits)
            mask = (prob > 0.5).float()  # (1,1,H,W)

        # -------- SAVE MASK (CPU) --------
        mask_cpu = mask.squeeze(0).cpu()        # (1,H,W)
        save_image(mask_cpu, os.path.join(args.out_dir, "masks", fname))

        # -------- VISUALIZATION (CPU ONLY) --------
        img_cpu = img.cpu()
        skt_cpu = skt.cpu()

        skt_vis  = skt_cpu.repeat(3, 1, 1)
        mask_vis = mask_cpu.squeeze(0).repeat(3, 1, 1)

        viz = torch.cat(
            [img_cpu, skt_vis, mask_vis],
            dim=2  # concatenate width-wise
        )

        save_image(viz, os.path.join(args.out_dir, "viz", fname))

    print("🎉 Editor v1 complete")
    print(f"📌 Masks saved to: {args.out_dir}/masks")
    print(f"📌 Viz saved to:   {args.out_dir}/viz")


if __name__ == "__main__":
    main()
