"""Train / fine-tune the U-Net on Islamabad tiles (optionally mixed with LoveDA).

    .venv/bin/python src/train.py --tag r3_test --epochs 2          # short test run
    .venv/bin/python src/train.py --tag r3 --loveda 200             # + 200 random LoveDA images / epoch
    .venv/bin/python src/train.py --tag r3 --resume                 # continue from models/r3_last.pt

Starts from models/r2_best.pt (--init). Validates on the held-out area (G-11) before training
(epoch 0) and after every epoch. Saves models/{tag}_last.pt every epoch (model + optimizer,
for --resume), models/{tag}_best.pt on a new best val mIoU, and outputs/{tag}/history.csv +
curves.png. Stops early when val mIoU has not improved for --patience epochs.
GPU memory is capped by config.GPU_MEM_LIMIT_GB (src/resources.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader, Subset  # noqa: E402

from src.classes import CLASS_NAMES, IGNORE, NUM_CLASSES  # noqa: E402
from src.datasets import TRAIN_TF, IslamabadTiles, LoveDAData, val_tf  # noqa: E402
from src.model import build_model, make_loss  # noqa: E402
from src.resources import get_device  # noqa: E402
from src.viz import save_learning_curves  # noqa: E402


# ---- IoU -----------------------------------------------------------------
def update_confusion(cm, logits, masks):
    """cm[true, pred] += pixel counts (ignore pixels skipped)."""
    preds = logits.argmax(dim=1)
    valid = masks != IGNORE
    idx = masks[valid] * NUM_CLASSES + preds[valid]
    cm += torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def iou_from_confusion(cm):
    """IoU per class; NaN for classes with no labels (e.g. no Water in G-11), so they can't
    pull the mean down. mIoU = np.nanmean(ious)."""
    cm = cm.double().cpu()
    overlap = cm.diag()
    union = cm.sum(0) + cm.sum(1) - overlap
    iou = (overlap / union.clamp(min=1)).numpy()
    iou[cm.sum(1).numpy() == 0] = np.nan
    return iou


# ---- One epoch -------------------------------------------------------------
def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and config.USE_BF16)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total = 0.0
    for imgs, msks in loader:
        imgs, msks = imgs.to(device, non_blocking=True), msks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            logits = model(imgs)
        loss = loss_fn(logits.float(), msks)       # loss in fp32 for stability
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    total = 0.0
    for imgs, msks in loader:
        imgs, msks = imgs.to(device), msks.to(device)
        with autocast(device):
            logits = model(imgs)
        total += loss_fn(logits.float(), msks).item()
        update_confusion(cm, logits, msks)
    ious = iou_from_confusion(cm)
    return total / len(loader), ious, float(np.nanmean(ious))


# ---- Main ------------------------------------------------------------------
def make_train_loader(isb, loveda, n_loveda, rng):
    """All Islamabad tiles + a fresh random pick of n_loveda LoveDA images each epoch."""
    ds = isb
    if loveda is not None and n_loveda > 0:
        pick = rng.choice(len(loveda), size=min(n_loveda, len(loveda)), replace=False)
        ds = ConcatDataset([isb, Subset(loveda, pick.tolist())])
    return DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True,
                      num_workers=config.NUM_WORKERS, pin_memory=True,
                      persistent_workers=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="name for checkpoints/outputs, e.g. r3")
    ap.add_argument("--init", default=str(config.MODELS / "r2_best.pt"),
                    help="weights to start from, or 'imagenet' to start fresh")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--lr", type=float, default=config.LR)
    ap.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE)
    ap.add_argument("--loveda", type=int, default=0, help="LoveDA images mixed in per epoch")
    ap.add_argument("--aug", choices=list(TRAIN_TF), default="strong",
                    help="training augmentation: r2 (Round 2) or strong (Round 3)")
    ap.add_argument("--resume", action="store_true", help="continue from models/{tag}_last.pt")
    args = ap.parse_args()

    device = get_device()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    out_dir = config.ROOT / "outputs" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    config.MODELS.mkdir(exist_ok=True)
    last_path, best_path = config.MODELS / f"{args.tag}_last.pt", config.MODELS / f"{args.tag}_best.pt"

    # Data
    isb_train = IslamabadTiles("train", TRAIN_TF[args.aug])
    val_loader = DataLoader(IslamabadTiles("val", val_tf), batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=config.NUM_WORKERS)
    loveda = LoveDAData(TRAIN_TF[args.aug]) if args.loveda > 0 else None
    print(f"train: {len(isb_train)} Islamabad tiles"
          + (f" + {args.loveda} of {len(loveda)} LoveDA / epoch" if loveda else "")
          + f" | val: {len(val_loader.dataset)} tiles ({', '.join(config.VAL_AREAS)}) | aug {args.aug}")

    # Model, optimizer, schedule
    model = build_model(pretrained=args.init == "imagenet")
    if args.init != "imagenet" and not args.resume:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    model.to(device)
    loss_fn = make_loss(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best, start = [], -1.0, 1
    if args.resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        print(f"resumed from {last_path.name} at epoch {ck['epoch']} (best mIoU {best:.3f})")

    def log(epoch, train_loss, val_loss, ious, m, secs, peak):
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "miou": m,
                        **dict(zip(CLASS_NAMES, ious.tolist())), "seconds": round(secs, 1),
                        "peak_gpu_gb": round(peak, 2)})
        tl = f"{train_loss:.3f}" if train_loss is not None else "  -  "
        print(f"epoch {epoch:2d}  train {tl}  val {val_loss:.3f}  mIoU {m:.3f}  "
              f"({secs:.0f}s, peak GPU {peak:.2f} GB)")
        print("    " + " | ".join(f"{n} {v:.2f}" for n, v in zip(CLASS_NAMES, ious) if not np.isnan(v)))
        with open(out_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        save_learning_curves(history, out_dir / "curves.png")

    def peak_gb():
        return torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

    if not history:   # epoch 0: how good is the starting model on the val area?
        t = time.time()
        vl, ious, m = validate(model, val_loader, loss_fn, device)
        log(0, None, vl, ious, m, time.time() - t, peak_gb())
        best = m
        torch.save(model.state_dict(), best_path)

    since_best = 0
    for epoch in range(start, args.epochs + 1):
        t = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loader = make_train_loader(isb_train, loveda, args.loveda, rng)
        tl = train_one_epoch(model, loader, loss_fn, optimizer, device)
        scheduler.step()
        vl, ious, m = validate(model, val_loader, loss_fn, device)
        log(epoch, tl, vl, ious, m, time.time() - t, peak_gb())

        if m > best:
            best, since_best = m, 0
            torch.save(model.state_dict(), best_path)
            print(f"    new best -> {best_path.name}")
        else:
            since_best += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history,
                    "best": best}, last_path)
        if since_best >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs")
            break

    print(f"\nbest val mIoU {best:.3f} -> {best_path.relative_to(config.ROOT)} | "
          f"curves -> {(out_dir / 'curves.png').relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
