"""Pictures for checking results (saved to files, no notebook needed)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.classes import CLASS_COLORS, CLASS_NAMES, NUM_CLASSES  # noqa: E402

CMAP = ListedColormap(CLASS_COLORS)
VMAX = NUM_CLASSES - 0.5


def colorize(mask):
    """Class mask -> RGB. UNKNOWN = light grey, IGNORE = black."""
    import numpy as np
    from matplotlib.colors import to_rgb
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for i, c in enumerate(CLASS_COLORS):
        rgb[mask == i] = [int(v * 255) for v in to_rgb(c)]
    rgb[mask == 254] = 200
    return rgb


def save_mask_compare(img, masks, titles, out_path):
    """Satellite next to one or more colorized masks."""
    n = len(masks) + 1
    fig, ax = plt.subplots(1, n, figsize=(7 * n, 7.5))
    ax[0].imshow(img); ax[0].set_title(titles[0])
    for a, m, t in zip(ax[1:], masks, titles[1:]):
        a.imshow(colorize(m), interpolation="nearest"); a.set_title(t)
    handles = [Patch(color=c, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES)]
    handles += [Patch(color="#c8c8c8", label="Unknown"), Patch(color="black", label="Ignore")]
    ax[-1].legend(handles=handles, loc="lower right", fontsize=9)
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def save_result(img, pred, conf, title, out_path):
    """Satellite | prediction overlay | confidence, side by side."""
    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    ax[0].imshow(img); ax[0].set_title(f"{title}: satellite")
    ax[1].imshow(img)
    ax[1].imshow(pred, cmap=CMAP, vmin=-0.5, vmax=VMAX, alpha=0.5, interpolation="nearest")
    ax[1].set_title("Prediction on top of satellite")
    ax[1].legend(handles=[Patch(color=c, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES)],
                 loc="lower right", fontsize=9)
    im = ax[2].imshow(conf, cmap="magma", vmin=0.2, vmax=1)
    ax[2].set_title("How sure the model is (dark = unsure)")
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def save_tile_overlays(tiles, out_path, alpha=0.45):
    """Check that tiles line up: each row = image | mask on top of image (Ignore left clear)."""
    import numpy as np
    fig, ax = plt.subplots(len(tiles), 2, figsize=(10, 5 * len(tiles)))
    for row, (name, img, mask) in zip(np.atleast_2d(ax), tiles):
        over = img.astype(np.float32)
        lab = mask < NUM_CLASSES
        over[lab] = (1 - alpha) * over[lab] + alpha * colorize(mask)[lab]
        row[0].imshow(img); row[0].set_title(name)
        row[1].imshow(over.astype(np.uint8), interpolation="nearest")
        row[1].set_title(f"labels on top ({(mask == 255).mean() * 100:.0f}% ignore, clear)")
        for a in row:
            a.axis("off")
    handles = [Patch(color=c, label=n) for c, n in zip(CLASS_COLORS, CLASS_NAMES)]
    fig.legend(handles=handles, loc="lower center", ncol=NUM_CLASSES, fontsize=10)
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out_path, dpi=80)
    plt.close(fig)


def save_error_map(img, gt, pred, classes, title, out_path):
    """Satellite | per-class errors: green = hit, red = predicted but not labeled, blue = missed."""
    import numpy as np
    fig, ax = plt.subplots(1, len(classes) + 1, figsize=(7 * (len(classes) + 1), 7.5))
    ax[0].imshow(img); ax[0].set_title(f"{title}: satellite")
    for a, c in zip(ax[1:], classes):
        g, p = gt == c, pred == c
        over = (img * 0.5).astype(np.uint8)
        over[g & p] = (40, 200, 40)
        over[~g & p] = (230, 40, 40)
        over[g & ~p] = (60, 110, 255)
        a.imshow(over, interpolation="nearest")
        a.set_title(f"{CLASS_NAMES[c]}: green hit | red extra | blue missed")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def save_learning_curves(history, out_path):
    """Loss (train vs val) and val IoU per class over the epochs."""
    import numpy as np
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    tr = [(h["epoch"], h["train_loss"]) for h in history if h["train_loss"] is not None]
    if tr:
        ax[0].plot(*zip(*tr), "o-", label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], "o-", label="val loss")
    ax[0].set_title("Loss (lower is better)"); ax[0].set_xlabel("epoch"); ax[0].legend()
    for name, color in zip(CLASS_NAMES, CLASS_COLORS):
        vals = [h[name] for h in history]
        if not all(np.isnan(vals)):
            ax[1].plot(ep, vals, "o-", color=color, label=name)
    ax[1].plot(ep, [h["miou"] for h in history], "k--", lw=2, label="mIoU")
    ax[1].set_title("Val IoU (higher is better; epoch 0 = before training)")
    ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


# Road colours in the check picture (bright, to stand out on the satellite; not the final map style)
ROAD_TYPE_COLORS = {"main": (255, 40, 40), "service": (255, 150, 0), "street": (255, 235, 0),
                    "footpath": (255, 255, 255)}


# Building colours by use in the check picture (Residential keeps the Building class colour)
USE_COLORS = {"Residential": (230, 90, 140), "Commercial": (40, 110, 255), "Religious": (0, 200, 90),
              "Educational": (255, 140, 0), "Institutional": (160, 60, 220),
              "Under construction": (130, 130, 130)}


def save_vector_check(img, feats, out_path, scale=1.0):
    """Polygons (filled + outlined) and road lines on the satellite. Roads coloured by road_type
    (main red, service orange, street yellow, footpath white); untyped: yellow, bridges cyan.
    Buildings coloured by use when set: residential pink, commercial blue, religious green,
    educational orange, institutional purple, under construction grey."""
    import cv2
    import numpy as np
    from matplotlib.colors import to_rgb
    base = img.copy()
    fill = img.copy()
    color = {n: tuple(int(v * 255) for v in to_rgb(c)) for n, c in zip(CLASS_NAMES, CLASS_COLORS)}
    for n, c in USE_COLORS.items():
        color["use:" + n] = c
    polys = [(g, {**p, "class": "use:" + p["use"]} if "use" in p else p)
             for g, p in feats if g.geom_type == "Polygon"]
    for g, p in polys:
        if p["class"] == "Vacant":
            continue
        cv2.fillPoly(fill, [np.round(np.asarray(g.exterior.coords) - 0.5).astype(np.int32)], color[p["class"]])
    out = cv2.addWeighted(fill, 0.45, base, 0.55, 0)
    vac = np.zeros(img.shape[:2], np.uint8)            # Vacant: faint fill only, so it doesn't swamp
    for g, p in feats:
        if g.geom_type == "Polygon" and p["class"] == "Vacant":
            cv2.fillPoly(vac, [np.round(np.asarray(g.exterior.coords) - 0.5).astype(np.int32)], 1)
    v = vac.astype(bool)
    out[v] = (0.82 * base[v] + 0.18 * np.array(color["Vacant"])).astype(np.uint8)
    for g, p in polys:
        if p["class"] == "Vacant":
            continue
        for ring in [g.exterior, *g.interiors]:
            cv2.polylines(out, [np.round(np.asarray(ring.coords) - 0.5).astype(np.int32)], True,
                          color[p["class"]], 2)
    for g, p in feats:
        if g.geom_type == "LineString":
            c = ROAD_TYPE_COLORS.get(p.get("road_type"), (255, 220, 0))
            if p["gap_bridge"] and "road_type" not in p:
                c = (0, 255, 255)
            cv2.polylines(out, [np.round(np.asarray(g.coords) - 0.5).astype(np.int32)], False, c,
                          5 if p.get("road_type") == "main" else 3)
    if scale != 1.0:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    from PIL import Image
    Image.fromarray(out).save(out_path, quality=90)
