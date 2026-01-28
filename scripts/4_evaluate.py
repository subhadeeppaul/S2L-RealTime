import os
import argparse
import numpy as np
from PIL import Image

def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0

def load_mask(path):
    return np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--mask_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted([f for f in os.listdir(args.image_dir) if f.endswith(".png")])

    print(f"Processing {len(files)} images...")

    for f in files:
        img_path = os.path.join(args.image_dir, f)
        mask_path = os.path.join(args.mask_dir, f)

        if not os.path.exists(mask_path):
            continue

        img = load_rgb(img_path)              # (H,W,3)
        mask = load_mask(mask_path)            # (H,W)

        mask = (mask > 0.5).astype(np.float32)
        mask = mask[..., None]                 # (H,W,1)

        masked_img = img * (1.0 - mask)

        out = (masked_img * 255).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(args.out_dir, f))

    print(f"✅ Masked inputs saved to: {args.out_dir}")

if __name__ == "__main__":
    main()
