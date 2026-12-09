"""Phase 6.3: site map from the vectors (run make_vectors.py first).

    .venv/bin/python scripts/render_map.py                  # FMC
    .venv/bin/python scripts/render_map.py --area F-7

Writes outputs/{area}/{tag}_site_map.png (A4 landscape, 300 dpi), .pdf and .geojson
(layer / type / use / name per feature).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

from PIL import Image  # noqa: E402

from src.render import load_features, map_geojson, render_site_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="FMC", choices=list(config.AREAS))
    ap.add_argument("--tag", default="r3")
    args = ap.parse_args()

    out_dir = config.ROOT / "outputs" / args.area
    info = json.loads((config.ISB_IMAGES / f"{args.area}.json").read_text())
    W, H = Image.open(config.ISB_IMAGES / f"{args.area}.png").size
    src = out_dir / f"{args.tag}_site.geojson"
    t = time.time()
    feats = load_features(src, info, W, H)
    base = out_dir / f"{args.tag}_site_map"
    paths = render_site_map(feats, info, W, H, config.MAP_PLACE_NAMES.get(args.area, args.area), base)
    paths.append(map_geojson(src, base.with_suffix(".geojson")))
    print(f"{args.area}: {len(feats)} features drawn in {time.time() - t:.1f}s")
    for p in paths:
        print(f"  -> {p.relative_to(config.ROOT)} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
