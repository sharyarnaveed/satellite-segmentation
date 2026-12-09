"""Phase 6, step 2: cleaned mask -> polygons + road centre lines -> GeoJSON.

    .venv/bin/python scripts/make_vectors.py                  # FMC, outputs/FMC/r3_clean.png
    .venv/bin/python scripts/make_vectors.py --area F-7       # run predict_area.py --area F-7 first

Writes outputs/{area}/{tag}_site.geojson (open in QGIS over Esri / Google satellite) and
{tag}_vectors_check.jpg. Checks the geo round trip: GeoJSON -> pixels must match the mask.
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
from collections import Counter  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from PIL import Image  # noqa: E402

from src.attributes import (add_building_use, add_road_types, drop_unmapped_spurs,  # noqa: E402
                            load_google_buildings, load_osm_places, load_osm_roads, use_google_buildings)
from src.classes import CLASS_NAMES  # noqa: E402
from src.vectorize import AREA_CLASSES, to_pixels, vectorize, write_geojson  # noqa: E402
from src.viz import save_vector_check  # noqa: E402


def rasterize(polys, shape):
    m = np.zeros(shape, np.uint8)
    for g in polys:
        cv2.fillPoly(m, [np.round(np.asarray(g.exterior.coords) - 0.5).astype(np.int32)], 1)
        for h in g.interiors:
            cv2.fillPoly(m, [np.round(np.asarray(h.coords) - 0.5).astype(np.int32)], 0)
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="FMC", choices=list(config.AREAS))
    ap.add_argument("--tag", default="r3")
    args = ap.parse_args()

    out_dir = config.ROOT / "outputs" / args.area
    mask = np.array(Image.open(out_dir / f"{args.tag}_clean.png"))
    img = np.array(Image.open(config.ISB_IMAGES / f"{args.area}.png").convert("RGB"))
    info = json.loads((config.ISB_IMAGES / f"{args.area}.json").read_text())

    t = time.time()
    feats = vectorize(mask, info)
    osm = load_osm_roads(args.area, info, mask.shape[1], mask.shape[0])
    add_road_types(feats, osm, info["m_per_px"])
    n_road = sum(p["class"] == "Road" for _, p in feats)
    drop_unmapped_spurs(feats, osm, info["m_per_px"], mask.shape[1], mask.shape[0])
    n_drop = n_road - sum(p["class"] == "Road" for _, p in feats)
    n_ours = sum(p["class"] == "Building" for _, p in feats)
    if config.BUILDINGS_FROM_GOOGLE:
        n_google, n_kept = use_google_buildings(
            feats, load_google_buildings(info, mask.shape[1], mask.shape[0]), info["m_per_px"])
    add_building_use(feats, load_osm_places(args.area, info, mask.shape[1], mask.shape[0]), info["m_per_px"])
    gj = out_dir / f"{args.tag}_site.geojson"
    write_geojson(feats, info, gj)
    print(f"{args.area}: {len(feats)} features in {time.time() - t:.1f}s -> {gj.relative_to(config.ROOT)} "
          f"({gj.stat().st_size / 1e6:.2f} MB)")
    n = Counter(p["class"] for _, p in feats)
    roads = [p for _, p in feats if p["class"] == "Road"]
    print("  " + ", ".join(f"{k} {v}" for k, v in n.items()))
    if config.BUILDINGS_FROM_GOOGLE:
        print(f"  buildings: {n_google} Google outlines + {n_kept} of our {n_ours} where Google has none")
    print(f"  dropped {n_drop} short dead-end road lines with no OSM match (OSM-mapped area)")
    print(f"  roads: {sum(p['length_m'] for p in roads) / 1000:.2f} km of centre line, "
          f"{sum(p['gap_bridge'] for p in roads)} gap bridges, widths (m) "
          f"p10/median/p90 = {np.percentile([p['width_m'] for p in roads], [10, 50, 90]).round(1).tolist()}")
    km = Counter()
    for p in roads:
        km[(p['road_type'], p['type_from'])] += p['length_m'] / 1000
    print("  road types (km, source):", ", ".join(f"{t} {s} {v:.2f}" for (t, s), v in sorted(km.items())))
    bl = [p for _, p in feats if p['class'] == 'Building']
    print("  building use (count, source):", ", ".join(
        f"{u} {s} {v}" for (u, s), v in sorted(Counter((p['use'], p['use_from']) for p in bl).items())))
    named = sum(p['length_m'] for p in roads if p['name']) / sum(p['length_m'] for p in roads)
    print(f"  named: {named:.0%} of road length, "
          f"{len({p['name'] for p in roads if p['name']})} names, e.g. {sorted({p['name'] for p in roads if p['name']})[:6]}")

    # Round trip: read the GeoJSON back, convert to pixels, compare with the mask
    # (buildings skipped when they come from Google: they no longer match our mask)
    back = json.loads(gj.read_text())["features"]
    print("  round trip GeoJSON -> pixels vs mask (IoU):", end=" ")
    for name in AREA_CLASSES:
        if name == "Building" and config.BUILDINGS_FROM_GOOGLE:
            continue
        polys = [to_pixels(shapely.from_geojson(json.dumps(f["geometry"])), info)
                 for f in back if f["properties"]["class"] == name]
        m = mask == CLASS_NAMES.index(name)
        if m.sum() == 0:
            continue
        r = rasterize(polys, mask.shape)
        print(f"{name} {(r & m).sum() / max((r | m).sum(), 1):.3f}", end="  ")
    print()

    chk = out_dir / f"{args.tag}_vectors_check.jpg"
    save_vector_check(img, feats, chk)
    print(f"  -> {chk.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
