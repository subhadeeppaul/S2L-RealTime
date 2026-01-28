import os, sys, argparse, time, json, csv
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torchvision.utils import save_image
from tqdm import tqdm

# allow "src" imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.locator.dataset import TripletDataset, safe_collate
from src.locator.model import UNetSmall
from src.locator.losses import total_loss


# ---------------------- SAFETY NET #1: GOD MODE SEED ----------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic = exact reproducibility (slightly slower)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"🔒 Seed set to {seed}. Deterministic mode: ON")
# -------------------------------------------------------------------------


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def update_dice_iou_running(pred_bin, target_bin, stats, eps=1e-6):
    """
    Correct epoch-level Dice/IoU aggregation.

    pred_bin, target_bin: (B,1,H,W) {0,1}
    stats: dict accumulators for intersection/union sums
    """
    pred = pred_bin.float()
    target = target_bin.float()

    inter = (pred * target).sum().item()
    pred_sum = pred.sum().item()
    tgt_sum  = target.sum().item()

    stats["inter"] += inter
    stats["pred_sum"] += pred_sum
    stats["tgt_sum"] += tgt_sum
    stats["n"] += pred.shape[0]  # number of samples (optional)


def finalize_dice_iou(stats, eps=1e-6):
    inter = stats["inter"]
    pred_sum = stats["pred_sum"]
    tgt_sum = stats["tgt_sum"]

    dice = (2.0 * inter + eps) / (pred_sum + tgt_sum + eps)
    iou  = (inter + eps) / (pred_sum + tgt_sum - inter + eps)
    return float(dice), float(iou)


def save_debug_images(x, y, logits, epoch, out_dir):
    """
    Saves grid: [Sketch | GT Mask | Pred Mask]
    (Pred is thresholded binary for clean interpretation)
    """
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        prob = torch.sigmoid(logits)
        pred_bin = (prob > 0.5).float()

        sketch = x[:, 3:4].repeat(1, 3, 1, 1)
        gt = y.repeat(1, 3, 1, 1)
        pred = pred_bin.repeat(1, 3, 1, 1)

        debug = torch.cat([sketch, gt, pred], dim=2)
        save_image(debug[:4], os.path.join(out_dir, f"epoch_{epoch:03d}_val.png"), nrow=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="outputs/locator_v1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--w_casl", type=float, default=0.5)
    ap.add_argument("--close_k", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # ---------------------- SAFETY NET #1: SEED FIRST ----------------------
    set_seed(args.seed)
    # ----------------------------------------------------------------------

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "viz"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)

    # ---------------------- SAFETY NET #2: CONFIG DUMP ---------------------
    args_path = os.path.join(args.out_dir, "args.json")
    with open(args_path, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"📝 Saved config to {args_path}")
    # ----------------------------------------------------------------------

    # ---------------------- SAFETY NET #3: CSV LOG -------------------------
    log_path = os.path.join(args.out_dir, "logs", "train_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "time_sec"])
    # ----------------------------------------------------------------------

    # Device
    if torch.cuda.is_available():
        device = "cuda"
        print(f"🚀 Training Locator on GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("⚠️ GPU not found. Training on CPU.")

    # Dataset
    print(f"📂 Loading dataset from {args.data_root} ...")
    ds = TripletDataset(args.data_root)

    n_val = int(len(ds) * args.val_frac)
    n_tr = len(ds) - n_val
    tr_ds, va_ds = random_split(ds, [n_tr, n_val], generator=torch.Generator().manual_seed(args.seed))
    print(f"   Train samples: {len(tr_ds)}, Val samples: {len(va_ds)}")

    # (Optional but useful): freeze val split list for paper reproducibility
    # This is "nice-to-have" but not required.
    try:
        val_list_path = os.path.join(args.out_dir, "val_split.txt")
        if not os.path.exists(val_list_path) and hasattr(va_ds, "indices") and hasattr(ds, "meta"):
            with open(val_list_path, "w") as f:
                for idx in va_ds.indices:
                    f.write(ds.meta[idx]["file"] + "\n")
            print(f"🧷 Saved val split list to {val_list_path}")
    except Exception:
        pass

    # Dataloaders
    tr = DataLoader(
        tr_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        collate_fn=safe_collate, persistent_workers=(args.num_workers > 0)
    )
    va = DataLoader(
        va_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=safe_collate, persistent_workers=(args.num_workers > 0)
    )

    # Model
    model = UNetSmall(in_ch=4, base=args.base).to(device)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # ---------------------- SAVE MODEL PARAM COUNT -------------------------
    total_params, trainable_params = count_parameters(model)
    print("🧠 Model Parameters:")
    print(f"   Total      : {total_params:,}")
    print(f"   Trainable  : {trainable_params:,}")

    param_path = os.path.join(args.out_dir, "model_params.txt")
    with open(param_path, "w") as f:
        f.write(f"Total parameters     : {total_params}\n")
        f.write(f"Trainable parameters : {trainable_params}\n")
        f.write(f"Model                : UNetSmall(in_ch={4}, base={args.base})\n")
    print(f"🧾 Saved model parameter count to {param_path}")
    # ----------------------------------------------------------------------

    # Best by Dice
    best_val_dice = -1.0

    print("\n🔥 Starting Training Loop...")

    for ep in range(1, args.epochs + 1):
        t0 = time.time()

        # ===================== TRAIN =====================
        model.train()
        tr_loss_sum = 0.0
        tr_steps = 0

        for batch in tqdm(tr, desc=f"Ep {ep} [Train]", leave=False):
            if batch is None:
                continue

            try:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                logits = model(x)
                loss, _ = total_loss(
                    logits, y, x,
                    w_bce=1.0, w_dice=1.0,
                    w_casl=args.w_casl,
                    close_k=args.close_k
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                tr_loss_sum += loss.item()
                tr_steps += 1

            except RuntimeError as e:
                print(f"⚠️ Skipping bad batch due to error: {e}")
                continue

        tr_loss = tr_loss_sum / max(1, tr_steps)

        # ===================== VALIDATION =====================
        model.eval()
        va_loss_sum = 0.0
        va_steps = 0

        stats = {"inter": 0.0, "pred_sum": 0.0, "tgt_sum": 0.0, "n": 0}

        with torch.no_grad():
            for i, batch in enumerate(tqdm(va, desc=f"Ep {ep} [Val]", leave=False)):
                if batch is None:
                    continue

                try:
                    x, y = batch
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    logits = model(x)
                    loss, _ = total_loss(
                        logits, y, x,
                        w_bce=1.0, w_dice=1.0,
                        w_casl=args.w_casl,
                        close_k=args.close_k
                    )

                    prob = torch.sigmoid(logits)
                    pred = (prob > 0.5).float()

                    update_dice_iou_running(pred, y, stats)

                    va_loss_sum += loss.item()
                    va_steps += 1

                    if i == 0:
                        save_debug_images(x, y, logits, ep, os.path.join(args.out_dir, "viz"))

                except RuntimeError as e:
                    print(f"⚠️ Skipping bad val batch: {e}")
                    continue

        va_loss = va_loss_sum / max(1, va_steps)
        va_dice, va_iou = finalize_dice_iou(stats)
        dt = time.time() - t0

        print(f"[Ep {ep:02d}] Train={tr_loss:.4f} | Val={va_loss:.4f} | Dice={va_dice:.4f} | IoU={va_iou:.4f} | Time={dt:.1f}s")

        # Append log
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([ep, tr_loss, va_loss, va_dice, va_iou, dt])

        # Save last
        last_path = os.path.join(args.out_dir, "ckpt", "last.pt")
        torch.save({
            "epoch": ep,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "args": vars(args),
        }, last_path)

        # Save best by Dice
        if va_dice > best_val_dice:
            best_val_dice = va_dice
            best_path = os.path.join(args.out_dir, "ckpt", "best.pt")
            torch.save({
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "args": vars(args),
            }, best_path)
            print(f"   ✅ Saved BEST checkpoint: {best_path} (Dice={best_val_dice:.4f})")

    print("\n🎉 Training Complete.")
    print(f"📌 Config: {args_path}")
    print(f"📌 Logs:   {log_path}")
    print(f"📌 Viz:    {os.path.join(args.out_dir, 'viz')}")
    print(f"📌 Ckpt:   {os.path.join(args.out_dir, 'ckpt')}")
    print(f"📌 Params: {param_path}")


if __name__ == "__main__":
    main()
