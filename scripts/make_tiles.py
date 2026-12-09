"""Step 5: cut the Islamabad training areas into 512 x 512 image + pseudo-mask tiles.

    .venv/bin/python scripts/make_tiles.py

Train areas: overlapping tiles (stride 256). Val area (config.VAL_AREAS, G-11): no overlap.
FMC (config.TEST_AREAS) is not tiled: it stays the test set, scored on the full image.
Tiles with more than TILE_MAX_IGNORE Ignore pixels are skipped.
Writes data/islamabad/tiles/{train,val}/{images,masks}/ and previews/tiles_check.jpg.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import shutil  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.classes import CLASS_NAMES, IGNORE, NUM_CLASSES  # noqa: E402
from src.viz import save_tile_overlays  # noqa: E402


def tile_positions(length, tile, stride):
    """Start positions covering the whole length; the last tile is pushed back to the edge."""
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def main():
    T = config.TILE_SIZE
    if config.ISB_TILES.exists():
        shutil.rmtree(config.ISB_TILES)     # re-cut from scratch so settings changes apply
    areas = [a for a in config.AREAS if a not in config.TEST_AREAS]
    totals = {"train": np.zeros(NUM_CLASSES + 1), "val": np.zeros(NUM_CLASSES + 1)}
    checks = []

    print(f"{'area':9s} split  kept skipped")
    for name in areas:
        split = "val" if name in config.VAL_AREAS else "train"
        stride = config.TILE_STRIDE_VAL if split == "val" else config.TILE_STRIDE_TRAIN
        img = np.array(Image.open(config.ISB_IMAGES / f"{name}.png").convert("RGB"))
        mask = np.array(Image.open(config.ISB_MASKS / f"{name}_pseudo.png"))
        assert img.shape[:2] == mask.shape, f"{name}: image {img.shape} vs mask {mask.shape}"
        assert not (mask == config.UNKNOWN).any(), f"{name}: pseudo mask still has UNKNOWN pixels"

        out_img = config.ISB_TILES / split / "images"
        out_msk = config.ISB_TILES / split / "masks"
        out_img.mkdir(parents=True, exist_ok=True)
        out_msk.mkdir(parents=True, exist_ok=True)

        kept = skipped = 0
        for y in tile_positions(img.shape[0], T, stride):
            for x in tile_positions(img.shape[1], T, stride):
                m = mask[y:y + T, x:x + T]
                if (m == IGNORE).mean() > config.TILE_MAX_IGNORE:
                    skipped += 1
                    continue
                im = img[y:y + T, x:x + T]
                stem = f"{name}_{y:04d}_{x:04d}"
                Image.fromarray(im).save(out_img / f"{stem}.png")
                Image.fromarray(m).save(out_msk / f"{stem}.png")
                totals[split][:NUM_CLASSES] += np.bincount(m[m < NUM_CLASSES], minlength=NUM_CLASSES)
                totals[split][NUM_CLASSES] += (m == IGNORE).sum()
                kept += 1
                if (y, x) == (T, T):         # one tile from the middle of each area, for the check
                    checks.append((f"{split}/{stem}", im, m))
        print(f"{name:9s} {split:5s} {kept:4d} {skipped:7d}")

    print("\nPixel share per class (%):")
    print(f"{'split':6s}" + "".join(f"{n[:8]:>9s}" for n in CLASS_NAMES) + "   Ignore")
    for split, t in totals.items():
        print(f"{split:6s}" + "".join(f"{v:9.1f}" for v in t / t.sum() * 100))

    out = config.ISB_PREVIEWS / "tiles_check.jpg"
    save_tile_overlays(checks, out)
    print(f"\nOverlay check -> {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
