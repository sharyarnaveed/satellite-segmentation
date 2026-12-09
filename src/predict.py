"""Predict on big images with a sliding window, plus the contrast stretch."""
import numpy as np
import torch
import torch.nn.functional as F

from src.classes import NUM_CLASSES
from src.datasets import val_tf


def _positions(length, tile, step):
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, step))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


@torch.inference_mode()
def predict_big(model, img, device, tile=1024, overlap=256):
    """Class probabilities (C, H, W) for an RGB uint8 image of any size.

    Overlapping windows are averaged so there are no seams at tile edges.
    One window at a time keeps GPU memory small (~1-2 GB at 1024 px).
    An image smaller than the window is run in one pass, padded only to a multiple of 32.
    """
    H, W = img.shape[:2]
    if H <= tile and W <= tile:
        tile = -(-max(H, W) // 32) * 32
    ph, pw = max(tile - H, 0), max(tile - W, 0)
    img_p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    Hp, Wp = img_p.shape[:2]

    probs = torch.zeros(NUM_CLASSES, Hp, Wp)
    counts = torch.zeros(Hp, Wp)
    step = tile - overlap
    model.eval()
    for y in _positions(Hp, tile, step):
        for x in _positions(Wp, tile, step):
            t = val_tf(image=img_p[y:y + tile, x:x + tile])["image"].unsqueeze(0).to(device)
            t = t.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=device.type == "cuda"):   # fp16, as on Kaggle
                p = F.softmax(model(t).float(), dim=1)[0].cpu()
            probs[:, y:y + tile, x:x + tile] += p
            counts[y:y + tile, x:x + tile] += 1
    return (probs / counts)[:, :H, :W].numpy()


def stretch(img, low=2, high=98):
    """Per-channel percentile contrast stretch (helps the hazy Islamabad imagery)."""
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], (low, high))
        out[..., c] = (img[..., c] - lo) / max(hi - lo, 1e-6) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def class_shares(pred):
    return np.bincount(pred.ravel(), minlength=NUM_CLASSES) / pred.size * 100


def binary_scores(gt, pred, c):
    """IoU / precision / recall of class c, treating every other pixel as 'not c'."""
    g, p = gt == c, pred == c
    tp = (g & p).sum()
    return {"iou": tp / max((g | p).sum(), 1),
            "precision": tp / max(p.sum(), 1),
            "recall": tp / max(g.sum(), 1)}
