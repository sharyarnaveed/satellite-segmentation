"""Score a model on FMC (the test area) against the Google building + OSM road labels.

    .venv/bin/python scripts/eval_fmc.py                                   # Round 2 baseline
    .venv/bin/python scripts/eval_fmc.py --model models/r3_best.pt --tag r3

Uses the full 1 km FMC image (data/islamabad/images/FMC.png) and FMC_base.png.
Only Building and Road have labels there. Unlabeled pixels count as "not building / not road",
so houses Google missed show up as "extra": precision reads low, but equally for every round.
Results are added to outputs/fmc_scores.csv so rounds can be compared.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402
import csv  # noqa: E402
from datetime import date  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.classes import CLASS_NAMES  # noqa: E402
from src.model import load_model  # noqa: E402
from src.predict import predict_big, stretch  # noqa: E402
from src.resources import get_device  # noqa: E402
from src.viz import save_error_map  # noqa: E402

SCORED = [1, 2]   # Building, Road


def binary_scores(gt, pred, c):
    g, p = gt == c, pred == c
    tp = (g & p).sum()
    return {"iou": tp / max((g | p).sum(), 1),
            "precision": tp / max(p.sum(), 1),
            "recall": tp / max(g.sum(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODELS / "r2_best.pt"))
    ap.add_argument("--tag", default="r2")
    args = ap.parse_args()

    device = get_device()
    model = load_model(args.model, device)
    img = np.array(Image.open(config.ISB_IMAGES / "FMC.png").convert("RGB"))
    gt = np.array(Image.open(config.ISB_MASKS / "FMC_base.png"))
    out_dir = config.ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "fmc_scores.csv"
    new_file = not csv_path.exists()

    print(f"FMC {img.shape[1]}x{img.shape[0]} px | labeled: "
          + ", ".join(f"{CLASS_NAMES[c]} {(gt == c).mean() * 100:.1f}%" for c in SCORED))
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["date", "tag", "model", "mode", "class", "iou", "precision", "recall"])
        for mode, x in (("plain", img), ("stretch", stretch(img))):
            pred = predict_big(model, x, device).argmax(0)
            print(f"\n[{args.tag} {mode}]      IoU  precision  recall")
            for c in SCORED:
                s = binary_scores(gt, pred, c)
                print(f"  {CLASS_NAMES[c]:9s} {s['iou']:6.3f} {s['precision']:10.3f} {s['recall']:7.3f}")
                w.writerow([date.today(), args.tag, Path(args.model).name, mode, CLASS_NAMES[c],
                            *(f"{s[k]:.4f}" for k in ("iou", "precision", "recall"))])
            out = out_dir / f"fmc_{args.tag}_{mode}_errors.png"
            save_error_map(x, gt, pred, SCORED, f"FMC {args.tag} ({mode})", out)
            print(f"  -> {out.relative_to(config.ROOT)}")
    print(f"\nScores added to {csv_path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
