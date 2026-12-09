"""Run a trained model on Faisal Margalla City and save the result pictures.

    .venv/bin/python scripts/test_fmc.py                       # r2_best.pt, 800 m, zoom 18
    .venv/bin/python scripts/test_fmc.py --model models/r3_best.pt --tag r3
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402
import time  # noqa: E402

from src.classes import CLASS_NAMES  # noqa: E402
from src.imagery import get_esri_image  # noqa: E402
from src.model import load_model  # noqa: E402
from src.predict import class_shares, predict_big, stretch  # noqa: E402
from src.resources import get_device  # noqa: E402
from src.viz import save_result  # noqa: E402

FMC = config.AREAS["FMC"]

# Round 2 results on Kaggle (800 m, zoom 18), to check the move from Kaggle worked
KAGGLE_R2 = {
    "plain":   [51.8, 3.8, 5.0, 0.0, 0.0, 38.3, 1.1],
    "stretch": [55.6, 12.2, 9.0, 0.2, 0.0, 22.9, 0.1],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODELS / "r2_best.pt"))
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--zoom", type=int, default=18)
    args = ap.parse_args()

    out_dir = config.ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    device = get_device()
    model = load_model(args.model, device)
    img, _ = get_esri_image(*FMC, size_m=args.size, zoom=args.zoom)
    print(f"FMC image {img.shape}")

    for mode, image in (("plain", img), ("stretch", stretch(img))):
        t = time.time()
        probs = predict_big(model, image, device)
        pred, conf = probs.argmax(0), probs.max(0)
        shares = class_shares(pred)
        out = out_dir / f"fmc_{args.tag}_{mode}.png"
        save_result(image, pred, conf, f"FMC {args.tag} ({mode})", out)
        print(f"\n[{mode}] {time.time() - t:.1f}s -> {out.relative_to(config.ROOT)}")
        print("  here:  " + " | ".join(f"{n} {s:4.1f}" for n, s in zip(CLASS_NAMES, shares)))
        if args.tag == "r2" and args.size == 800 and args.zoom == 18:
            ref = KAGGLE_R2[mode]
            print("  kaggle:" + " | ".join(f"{n} {s:4.1f}" for n, s in zip(CLASS_NAMES, ref)))
            print(f"  biggest difference: {max(abs(a - b) for a, b in zip(shares, ref)):.1f} points")

    if device.type == "cuda":
        import torch
        print(f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB "
              f"(cap {config.GPU_MEM_LIMIT_GB} GB)")


if __name__ == "__main__":
    main()
