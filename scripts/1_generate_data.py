"""
STEP 1: Synthetic Data Generation (v1_qc_10k)
"""
import os
import sys
import random
import json
import numpy as np
from tqdm import tqdm
from PIL import Image

# Add 'src' to path so imports work
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_factory.module_g1_random_mask import generate_random_mask
from src.data_factory.sketch_randomization import mask_to_messy_sketch

# CONFIG
RAW_IMG_DIR = "data/raw/coco/train2017"
OUT_DIR = "data/synthetic/v1_qc_10k"
NUM_SAMPLES = 10000
IMAGE_SIZE = 512

def main():
    if not os.path.exists(RAW_IMG_DIR):
        print(f"❌ Error: RAW_IMG_DIR not found at {RAW_IMG_DIR}")
        print("   Please download COCO images first or update the path.")
        return

    # Setup directories
    os.makedirs(f"{OUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/masks", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/sketches", exist_ok=True)
    
    img_files = [f for f in os.listdir(RAW_IMG_DIR) if f.endswith(('.jpg', '.png'))]
    random.shuffle(img_files)
    
    print(f"🚀 Starting Data Factory v1. Generating {NUM_SAMPLES} samples...")
    
    meta = []
    
    for idx, fname in enumerate(tqdm(img_files[:NUM_SAMPLES])):
        try:
            img_path = os.path.join(RAW_IMG_DIR, fname)
            
            # Load & Resize
            img = Image.open(img_path).convert("RGB")
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
            img_np = np.array(img)
            
            # 1. Generate Random Mask (The "What")
            mask = generate_random_mask(IMAGE_SIZE, IMAGE_SIZE)
            
            # 2. Generate Messy Sketch (The "How")
            sketch = mask_to_messy_sketch(mask)
            
            # Save
            base = f"{idx:06d}"
            Image.fromarray(img_np).save(f"{OUT_DIR}/images/{base}.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(f"{OUT_DIR}/masks/{base}.png")
            Image.fromarray((sketch * 255).astype(np.uint8)).save(f"{OUT_DIR}/sketches/{base}.png")
            
            meta.append({
                "id": base,
                "file": fname
            })
        except Exception as e:
            print(f"Skipping {fname}: {e}")
            continue

    # Save metadata
    with open(f"{OUT_DIR}/meta.json", "w") as f:
        json.dump(meta, f)

    print(f"\n✅ Done! Check {OUT_DIR}/sketches to see if they look 'messy' enough.")

if __name__ == "__main__":
    main()