"""Clean a predicted class mask before turning it into polygons / lines.

1. Building opening: shave thin bits off building edges (the model draws them a bit too wide).
2. Small blobs: any class patch below its minimum area is removed and filled from its neighbours.
3. Building holes: small holes inside buildings (e.g. courtyards misread as Other) are filled.
4. Streets through empty plots: long thin "Other" strips with Vacant on both sides -> Road.
Areas are in m2 so the same settings work at other zoom levels.
"""
import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

import config
from src.classes import CLASS_NAMES

UNSET = 250   # temporary value for removed pixels, refilled from the nearest kept class


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def remove_small(mask, cls, min_px):
    lab, _ = ndimage.label(mask == cls)
    sizes = np.bincount(lab.ravel())
    small = sizes < min_px
    small[0] = False
    mask[small[lab]] = UNSET


def fill_from_neighbours(mask):
    unset = mask == UNSET
    if unset.any():
        idx = ndimage.distance_transform_edt(unset, return_distances=False, return_indices=True)
        mask = mask[tuple(idx)]
    return mask


def clean_mask(pred, m_per_px, min_blob_m2=None, hole_m2=None, open_px=None):
    min_blob_m2 = config.CLEAN_MIN_BLOB_M2 if min_blob_m2 is None else min_blob_m2
    hole_m2 = config.CLEAN_BUILDING_HOLE_M2 if hole_m2 is None else hole_m2
    open_px = config.CLEAN_BUILDING_OPEN_PX if open_px is None else open_px
    px_m2 = m_per_px ** 2
    B = CLASS_NAMES.index("Building")
    out = pred.astype(np.uint8).copy()

    if open_px > 0:
        b = out == B
        out[b & ~ndimage.binary_opening(b, structure=disk(open_px))] = UNSET
        out = fill_from_neighbours(out)

    for name, m2 in min_blob_m2.items():
        remove_small(out, CLASS_NAMES.index(name), m2 / px_m2)
    out = fill_from_neighbours(out)

    if hole_m2 > 0:
        b = out == B
        holes, _ = ndimage.label(ndimage.binary_fill_holes(b) & ~b)
        sizes = np.bincount(holes.ravel())
        small = sizes < hole_m2 / px_m2
        small[0] = False
        out[small[holes]] = B
    return strips_to_road(out, m_per_px)


def strips_to_road(mask, m_per_px):
    O_, R_, V_ = (CLASS_NAMES.index(n) for n in ("Other", "Road", "Vacant"))
    other = (mask == O_).astype(np.uint8)
    r = int(round(config.STRIP_MAX_WIDTH_M / 2 / m_per_px))
    wide = cv2.morphologyEx(other, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    thin = other.astype(bool) & ~wide.astype(bool)
    lab, n = ndimage.label(thin)
    length = np.bincount(lab[skeletonize(thin)], minlength=n + 1) * m_per_px
    area = np.bincount(lab.ravel(), minlength=n + 1) * m_per_px ** 2
    cand = np.nonzero((length >= config.STRIP_MIN_LENGTH_M)
                      & (area / np.maximum(length, 1e-6) >= config.STRIP_MIN_WIDTH_M))[0]
    keep = np.zeros(n + 1, bool)
    boxes = ndimage.find_objects(lab)
    for i in cand[cand > 0]:
        s = tuple(slice(max(a.start - 4, 0), a.stop + 4) for a in boxes[i - 1])
        comp = (lab[s] == i).astype(np.uint8)
        ring = cv2.dilate(comp, np.ones((7, 7), np.uint8)).astype(bool) & ~thin[s]
        keep[i] = ring.any() and (mask[s][ring] == V_).mean() >= config.STRIP_MIN_VACANT
    out = mask.copy()
    out[keep[lab]] = R_
    return out
