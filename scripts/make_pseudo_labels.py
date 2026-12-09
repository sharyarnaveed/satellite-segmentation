"""Step 4: pseudo-label the UNKNOWN pixels of the Islamabad base masks.

    .venv/bin/python scripts/make_pseudo_labels.py
    .venv/bin/python scripts/make_pseudo_labels.py --conf 0.7     # try another threshold

Writes data/islamabad/masks/{area}_pseudo.png and previews/{area}_pseudo.jpg.
Base masks are never changed, so this can be re-run with other settings any time.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.classes import CLASS_NAMES, IGNORE  # noqa: E402
from src.model import load_model  # noqa: E402
from src.predict import predict_big, stretch  # noqa: E402
from src.pseudo import make_pseudo_mask, predict_tta  # noqa: E402
from src.resources import get_device  # noqa: E402
from src.viz import save_mask_compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=config.PSEUDO_CONF)
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()
    tta = config.PSEUDO_TTA and not args.no_tta

    device = get_device()
    model = load_model(config.PSEUDO_MODEL, device)
    areas = [a for a in config.AREAS if a not in config.TEST_AREAS]
    print(f"model {config.PSEUDO_MODEL.name} | conf >= {args.conf} | TTA {tta} | "
          f"classes {config.PSEUDO_CLASSES}\n")

    header = f"{'area':9s} " + " ".join(f"{n[:6]:>6s}" for n in CLASS_NAMES) + "  Ignore  | from model"
    print(header + "\n" + "-" * len(header))
    for name in areas:
        t = time.time()
        img = np.array(Image.open(config.ISB_IMAGES / f"{name}.png").convert("RGB"))
        base = np.array(Image.open(config.ISB_MASKS / f"{name}_base.png"))
        x = stretch(img) if config.PSEUDO_STRETCH else img
        probs = predict_tta(model, x, device) if tta else predict_big(model, x, device)

        out, pred, conf = make_pseudo_mask(base, probs, img, conf_thr=args.conf)
        Image.fromarray(out).save(config.ISB_MASKS / f"{name}_pseudo.png")
        save_mask_compare(img, [base, out],
                          [f"{name}: satellite", "Base (Google + OSM)", f"Pseudo (conf >= {args.conf})"],
                          config.ISB_PREVIEWS / f"{name}_pseudo.jpg")

        shares = [(out == i).mean() * 100 for i in range(len(CLASS_NAMES))]
        filled = ((base == 254) & (out != IGNORE)).sum() / max((base == 254).sum(), 1) * 100
        print(f"{name:9s} " + " ".join(f"{s:6.1f}" for s in shares) +
              f"  {(out == IGNORE).mean() * 100:6.1f}  | {filled:4.1f}% of unknown filled ({time.time() - t:.0f}s)")

    if device.type == "cuda":
        import torch
        print(f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB "
              f"(cap {config.GPU_MEM_LIMIT_GB} GB)")


if __name__ == "__main__":
    main()
