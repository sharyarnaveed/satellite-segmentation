"""Step 1: build the Islamabad dataset (imagery + Google buildings + OSM roads + base masks).

Run from the project root:
    .venv/bin/python scripts/make_islamabad_data.py            # everything, skips what exists
    .venv/bin/python scripts/make_islamabad_data.py --only images
    .venv/bin/python scripts/make_islamabad_data.py --force masks

Each stage saves its result and is skipped next time, so re-runs cost nothing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()   # before numpy is imported

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src import labels  # noqa: E402
from src.imagery import get_esri_image, image_bounds  # noqa: E402

STAGES = ["images", "buildings", "roads", "masks"]
BUILDINGS_CSV = config.ISB_FOOTPRINTS / "google_buildings.csv"
ROADS_JSON = config.ISB_FOOTPRINTS / "osm_roads.json"


def load_area(name):
    img = np.array(Image.open(config.ISB_IMAGES / f"{name}.png").convert("RGB"))
    info = json.loads((config.ISB_IMAGES / f"{name}.json").read_text())
    return img, info


def area_boxes():
    """Label boxes (image extent + margin) for every area, from the saved image info."""
    boxes = []
    for name in config.AREAS:
        img, info = load_area(name)
        H, W = img.shape[:2]
        boxes.append(image_bounds(info, W, H, margin_m=config.LABEL_MARGIN_M))
    return boxes


def stage_images(force):
    config.ISB_IMAGES.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon) in config.AREAS.items():
        png = config.ISB_IMAGES / f"{name}.png"
        if png.exists() and not force:
            print(f"  {name}: exists, skip")
            continue
        img, info = get_esri_image(lat, lon, size_m=config.AREA_SIZE_M, zoom=config.ZOOM)
        Image.fromarray(img).save(png)
        (config.ISB_IMAGES / f"{name}.json").write_text(json.dumps(info))
        print(f"  {name}: {img.shape}")


def stage_buildings(force):
    if BUILDINGS_CSV.exists() and not force:
        print("  google_buildings.csv exists, skip")
        return
    labels.stream_google_buildings(area_boxes(), BUILDINGS_CSV)


def stage_roads(force):
    if ROADS_JSON.exists() and not force:
        print("  osm_roads.json exists, skip")
        return
    labels.fetch_osm_roads(area_boxes(), ROADS_JSON)


def stage_masks(force):
    config.ISB_MASKS.mkdir(parents=True, exist_ok=True)
    config.ISB_PREVIEWS.mkdir(parents=True, exist_ok=True)
    rings = labels.load_google_rings(BUILDINGS_CSV)
    roads = json.loads(ROADS_JSON.read_text())
    print(f"  {len(rings):,} buildings (conf >= {config.GOOGLE_MIN_CONF}), {len(roads):,} roads")
    for name in config.AREAS:
        out = config.ISB_MASKS / f"{name}_base.png"
        if out.exists() and not force:
            print(f"  {name}: exists, skip")
            continue
        img, info = load_area(name)
        H, W = img.shape[:2]
        m = labels.make_base_mask(info, W, H, roads, rings)
        Image.fromarray(m).save(out)
        Image.fromarray(labels.mask_overlay(img, m)).save(config.ISB_PREVIEWS / f"{name}_overlay.jpg",
                                                         quality=85)
        b, r, u = ((m == v).mean() * 100 for v in (1, 2, config.UNKNOWN))
        print(f"  {name:9s} Building {b:4.1f}% | Road {r:4.1f}% | Unknown {u:4.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=STAGES, help="run just one stage")
    ap.add_argument("--force", choices=STAGES, help="redo this stage even if its output exists")
    args = ap.parse_args()
    for stage in STAGES:
        if args.only and stage != args.only:
            continue
        print(f"[{stage}]")
        globals()[f"stage_{stage}"](force=args.force == stage)


if __name__ == "__main__":
    main()
