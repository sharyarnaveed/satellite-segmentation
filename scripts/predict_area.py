"""Phase 6, step 1: predict an Islamabad area with the map model and clean the mask.

    .venv/bin/python scripts/predict_area.py                 # FMC with models/r3_best.pt
    .venv/bin/python scripts/predict_area.py --area F-7

Uses data/islamabad/images/{area}.png (plain, no stretch: best for Round 3).
Writes outputs/{area}/{tag}_raw.png + {tag}_clean.png (class masks) and {tag}_clean_check.jpg.
If the area has labels (FMC_base.png), prints Building / Road IoU before and after cleaning.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

from src.classes import CLASS_NAMES  # noqa: E402
from src.model import load_model  # noqa: E402
from src.postprocess import clean_mask  # noqa: E402
from src.predict import binary_scores, class_shares, predict_big  # noqa: E402
from src.resources import get_device  # noqa: E402
from src.viz import save_mask_compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="FMC", choices=list(config.AREAS))
    ap.add_argument("--model", default=str(config.MAP_MODEL))
    ap.add_argument("--tag", default="r3")
    args = ap.parse_args()

    img = np.array(Image.open(config.ISB_IMAGES / f"{args.area}.png").convert("RGB"))
    mpp = json.loads((config.ISB_IMAGES / f"{args.area}.json").read_text())["m_per_px"]
    device = get_device()
    model = load_model(args.model, device)
    raw = predict_big(model, img, device).argmax(0).astype(np.uint8)
    clean = clean_mask(raw, mpp)

    out_dir = config.ROOT / "outputs" / args.area
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(raw).save(out_dir / f"{args.tag}_raw.png")
    Image.fromarray(clean).save(out_dir / f"{args.tag}_clean.png")
    save_mask_compare(img, [raw, clean], [f"{args.area}: satellite", f"{args.tag} raw", f"{args.tag} cleaned"],
                      out_dir / f"{args.tag}_clean_check.jpg")

    print(f"{args.area} {img.shape[1]}x{img.shape[0]} px, {mpp:.3f} m/px")
    print("class share %  " + " | ".join(f"{n} {s:.1f}" for n, s in zip(CLASS_NAMES, class_shares(clean))))
    for name, m in (("raw", raw), ("cleaned", clean)):
        pieces = {n: ndimage.label(m == c)[1] for c, n in enumerate(CLASS_NAMES) if n != "Other"}
        print(f"{name:8s} pieces: " + ", ".join(f"{n} {k}" for n, k in pieces.items()))
    base = config.ISB_MASKS / f"{args.area}_base.png"
    if args.area in config.TEST_AREAS and base.exists():
        gt = np.array(Image.open(base))
        for name, m in (("raw", raw), ("cleaned", clean)):
            s = [binary_scores(gt, m, c)["iou"] for c in (1, 2)]
            print(f"{name:8s} IoU vs Google/OSM: Building {s[0]:.3f}, Road {s[1]:.3f}")
    print(f"-> {(out_dir / f'{args.tag}_clean_check.jpg').relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
