"""Phase 8: one command from a lat/lon to the site map.

    .venv/bin/python scripts/make_site_map.py --lat 33.68956 --lon 72.81538 --name FMC
    .venv/bin/python scripts/make_site_map.py --lat 33.70 --lon 73.01            # any place

Steps: Esri image -> model -> cleaned mask -> vectors (Google + our buildings, OSM road types,
building use) -> site map. Writes outputs/{name}/site_image.png, site_mask.png, site.geojson,
site_map.png / .pdf / .geojson. Downloads (tiles, OSM, Google buildings) are cached, so a re-run is fast.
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

from src import labels  # noqa: E402
from src.attributes import (add_building_use, add_road_types, drop_unmapped_spurs,  # noqa: E402
                            load_google_buildings, load_osm_places, load_osm_roads, use_google_buildings)
from src.imagery import get_esri_image, image_bounds  # noqa: E402
from src.model import load_model  # noqa: E402
from src.postprocess import clean_mask  # noqa: E402
from src.predict import predict_big  # noqa: E402
from src.render import load_features, map_geojson, render_site_map  # noqa: E402
from src.resources import get_device  # noqa: E402
from src.vectorize import vectorize, write_geojson  # noqa: E402


def google_csv(name, info, W, H):
    """Our 7 areas share google_buildings.csv; a new place streams its own file once."""
    if name in config.AREAS:
        return config.ISB_FOOTPRINTS / "google_buildings.csv"
    path = config.ISB_FOOTPRINTS / f"google_buildings_{name}.csv"
    if not path.exists():
        print("  Google buildings: streaming the region file once for this place (a few minutes)...")
        labels.stream_google_buildings([image_bounds(info, W, H, config.LABEL_MARGIN_M)], path)
    return path


def make_site_map(lat, lon, name=None, size_m=config.AREA_SIZE_M, place=None):
    name = name or f"{lat:.5f}_{lon:.5f}"
    place = place or config.MAP_PLACE_NAMES.get(name, f"{lat:.5f}, {lon:.5f}")
    out = config.ROOT / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()

    print("1/4 image")
    img, info = get_esri_image(lat, lon, size_m=size_m, zoom=config.ZOOM)
    H, W = img.shape[:2]
    Image.fromarray(img).save(out / "site_image.png")

    print("2/4 model")
    device = get_device()
    model = load_model(str(config.MAP_MODEL), device)
    mask = clean_mask(predict_big(model, img, device).argmax(0).astype(np.uint8), info["m_per_px"])
    Image.fromarray(mask).save(out / "site_mask.png")
    del model

    print("3/4 vectors + OSM / Google")
    mpp = info["m_per_px"]
    feats = vectorize(mask, info)
    osm = load_osm_roads(name, info, W, H)
    add_road_types(feats, osm, mpp)
    drop_unmapped_spurs(feats, osm, mpp, W, H)
    if config.BUILDINGS_FROM_GOOGLE:
        use_google_buildings(feats, load_google_buildings(info, W, H, google_csv(name, info, W, H)), mpp)
    add_building_use(feats, load_osm_places(name, info, W, H), mpp)
    gj = out / "site.geojson"
    write_geojson(feats, info, gj)

    print("4/4 map")
    base = out / "site_map"
    paths = render_site_map(load_features(gj, info, W, H), info, W, H, place, base)
    paths.append(map_geojson(gj, base.with_suffix(".geojson")))
    print(f"done in {time.time() - t:.0f}s")
    for p in paths:
        print(f"  -> {p.relative_to(config.ROOT)}")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--name", help="folder name under outputs/ (default: lat_lon)")
    ap.add_argument("--size", type=float, default=config.AREA_SIZE_M, help="image side in metres")
    ap.add_argument("--place", help="place name printed on the map")
    args = ap.parse_args()
    make_site_map(args.lat, args.lon, args.name, args.size, args.place)


if __name__ == "__main__":
    main()
