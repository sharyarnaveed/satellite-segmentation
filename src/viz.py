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
