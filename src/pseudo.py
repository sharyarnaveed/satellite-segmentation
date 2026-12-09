"""Pseudo-labels: fill UNKNOWN pixels of a base mask with confident model predictions.

Rules (settings in config.py):
- Google buildings (1) and OSM roads (2) are never changed.
- An UNKNOWN pixel gets class c from the model only if c is in PSEUDO_CLASSES and
  confidence >= PSEUDO_CONF.
- Green rules (the Round 2 model cannot see lawns, it calls them "Other"):
    * model says Other/Vacant on a green pixel -> IGNORE (don't teach "lawn = Other")
    * green + smooth texture, not confidently Forest/Building -> Grass
- Everything else that was UNKNOWN becomes IGNORE (not used in training). This includes
  pixels the model calls Building/Road (likely houses Google missed) and Water (shadows).
- A thin ring around buildings/roads and tiny specks also become IGNORE.
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

import config
from src.classes import CLASS_NAMES, IGNORE, UNKNOWN
from src.predict import predict_big

OTHER, BUILDING, FOREST, GRASS, VACANT = (CLASS_NAMES.index(n) for n in
                                          ("Other", "Building", "Forest", "Grass", "Vacant"))


def predict_tta(model, img, device):
    """Average probabilities over: original, horizontal flip, vertical flip, 90-degree rotation."""
    probs = predict_big(model, img, device)
    probs += predict_big(model, img[:, ::-1].copy(), device)[:, :, ::-1]
    probs += predict_big(model, img[::-1].copy(), device)[:, ::-1]
    probs += np.rot90(predict_big(model, np.rot90(img).copy(), device), k=-1, axes=(1, 2))
    return probs / 4


def green_features(img, win=7):
    """Per-pixel greenness (3*g - 1 on chromaticity), texture (brightness std) and brightness."""
    f = img.astype(np.float32)
    g = f[..., 1] / (f.sum(2) + 1e-6)
    exg = ndimage.uniform_filter(3 * g - 1, win)
    gray = f.mean(2)
    m = ndimage.uniform_filter(gray, win)
    m2 = ndimage.uniform_filter(gray ** 2, win)
    tex = np.sqrt(np.maximum(m2 - m * m, 0))
    return exg, tex, m


def _near_labels(base, px):
    """True for pixels within `px` of a building or road."""
    labeled = ((base == 1) | (base == 2)).astype(np.uint8) * 255
    grown = Image.fromarray(labeled).filter(ImageFilter.MaxFilter(2 * px + 1))
    return np.array(grown) > 0


def _remove_small(out, cls, min_px):
    comp, n = ndimage.label(out == cls)
    if n == 0:
        return
    small = np.bincount(comp.ravel()) < min_px
    small[0] = False                      # 0 = background, not a blob
    out[small[comp]] = IGNORE


def make_pseudo_mask(base, probs, img,
                     conf_thr=config.PSEUDO_CONF,
                     classes=config.PSEUDO_CLASSES,
                     min_blob=config.PSEUDO_MIN_BLOB_PX,
                     edge_px=config.PSEUDO_EDGE_PX):
    pred = probs.argmax(0).astype(np.uint8)
    conf = probs.max(0)
    allowed = [CLASS_NAMES.index(c) for c in classes]
    sure = conf >= conf_thr

    unknown = base == UNKNOWN
    out = base.copy()
    out[unknown] = IGNORE
    keep = unknown & np.isin(pred, allowed) & sure
    out[keep] = pred[keep]

    # Green rules
    exg, tex, bright = green_features(img)
    green = (exg >= config.GREEN_EXG) & (bright >= config.GREEN_MIN_BRIGHT)
    out[unknown & green & np.isin(out, [OTHER, VACANT])] = IGNORE
    model_says_solid = sure & np.isin(pred, [FOREST, BUILDING])
    grass = unknown & green & (tex <= config.GRASS_MAX_TEXTURE) & ~model_says_solid
    out[grass] = GRASS

    if edge_px > 0:
        out[unknown & _near_labels(base, edge_px)] = IGNORE

    for c in set(allowed + [GRASS]):
        _remove_small(out, c, config.GRASS_MIN_BLOB_PX if c == GRASS else min_blob)
    return out, pred, conf
