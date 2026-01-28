import os
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class TripletDataset(Dataset):
    """
    Dataset layout (directory-based):

    data/synthetic/v1_qc_10k/
      ├── images/
      │     └── 000001.png
      ├── masks/
      │     └── 000001.png
      ├── sketches/
      │     └── 000001.png
      └── meta_clean.json   (list of dicts with key: "file")
    """

    def __init__(self, root_dir, meta_file="meta_clean.json"):
        self.root_dir = root_dir
        meta_path = os.path.join(root_dir, meta_file)

        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_file} not found at {meta_path}")

        with open(meta_path, "r") as f:
            self.meta = json.load(f)

        if len(self.meta) == 0:
            raise RuntimeError(f"{meta_file} is empty")

        self.img_dir = os.path.join(root_dir, "images")
        self.msk_dir = os.path.join(root_dir, "masks")
        self.skt_dir = os.path.join(root_dir, "sketches")

        print("📌 Using directory-based dataset layout:")
        print(f"   images/   -> {self.img_dir}")
        print(f"   masks/    -> {self.msk_dir}")
        print(f"   sketches/ -> {self.skt_dir}")

    def __len__(self):
        return len(self.meta)

    @staticmethod
    def _load_rgb01(path):
        return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0

    @staticmethod
    def _load_gray01(path):
        return np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0

    def __getitem__(self, idx):
        rec = self.meta[idx]
        fname = rec["file"]

        img_path = os.path.join(self.img_dir, fname)
        msk_path = os.path.join(self.msk_dir, fname)
        skt_path = os.path.join(self.skt_dir, fname)

        # ---------- HARD SAFETY 1: missing files ----------
        if not (os.path.exists(img_path) and os.path.exists(msk_path) and os.path.exists(skt_path)):
            return None

        # ---------- HARD SAFETY 2: corrupted files ----------
        try:
            img = self._load_rgb01(img_path)   # (H, W, 3)
            msk = self._load_gray01(msk_path)  # (H, W)
            skt = self._load_gray01(skt_path)  # (H, W)
        except Exception as e:
            print(f"⚠️ Corrupt file skipped: {fname} ({e})")
            return None

        # ---------- HARD SAFETY 3: shape sanity ----------
        if img.ndim != 3 or msk.ndim != 2 or skt.ndim != 2:
            return None

        # ---------- tensor conversion ----------
        img = torch.from_numpy(img).permute(2, 0, 1)   # (3, H, W)
        msk = torch.from_numpy(msk)[None, ...]         # (1, H, W)
        skt = torch.from_numpy(skt)[None, ...]         # (1, H, W)

        x = torch.cat([img, skt], dim=0)               # (4, H, W)
        y = (msk > 0.5).float()                        # binary mask

        return x, y


def safe_collate(batch):
    """
    Drops None samples safely.
    This keeps DataLoader alive even with bad data.
    """
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    xs, ys = zip(*batch)
    return torch.stack(xs, 0), torch.stack(ys, 0)
