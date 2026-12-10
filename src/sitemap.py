"""lat/lon -> site map. Used by scripts/make_site_map.py (command line) and api/ (web app).

Steps: [Google buildings, new places only] -> Esri image -> model -> cleaned mask -> vectors
(Google + our buildings, OSM road types, building use) -> site map PNG / PDF / GeoJSON + summary.

For a new place the Google download runs in the background while the image and model steps run.
`progress(stage, fraction=None, note=None)` reports where we are (the web app's progress bar).
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

import config
from src import google_cache
from src.attributes import (add_building_use, add_road_types, drop_unmapped_spurs,
                            load_google_buildings, load_osm_places, load_osm_roads, use_google_buildings)
from src.classes import CLASS_COLORS, CLASS_NAMES
from src.imagery import best_zoom, get_esri_image, image_bounds, meters_per_pixel, pixel_box
from src.model import load_model
from src.postprocess import clean_mask
from src.predict import predict_big
from src.render import load_features, map_geojson, render_site_map
from src.vectorize import vectorize, write_geojson

STAGES = {"google": "New site: getting Google building data for accuracy (first time only)",
          "image": "Downloading the satellite image",
          "model": "Running the model",
          "vectors": "Roads, buildings and names (OSM + Google)",
          "map": "Drawing the map"}


def site_frame(lat, lon, size_m, zoom=config.ZOOM):
    """(info, W, H) of the image get_esri_image will return, without downloading anything."""
    x0, y0, x1, y1 = pixel_box(lat, lon, size_m, zoom)
    info = {"zoom": zoom, "x0": x0, "y0": y0, "m_per_px": meters_per_pixel(lat, zoom), "center": [lat, lon]}
    return info, x1 - x0, y1 - y0


def google_bounds(lat, lon, size_m):
    info, W, H = site_frame(lat, lon, size_m)
    return image_bounds(info, W, H, config.LABEL_MARGIN_M)


def is_new_site(lat, lon, size_m):
    """True if this site needs the one-time Google download (a few minutes)."""
    return config.BUILDINGS_FROM_GOOGLE and not google_cache.covered(google_bounds(lat, lon, size_m))


def _print_progress(stage, fraction=None, note=None):
    """Command-line progress. Image tiles are reported only every 25%, not once per tile."""
    if stage == "image" and fraction is not None:
        step = int(fraction * 4)
        if step == getattr(_print_progress, "last_image_step", None):
            return
        _print_progress.last_image_step = step
        print(f"[image] {note} tiles")
        return
    print(f"[{stage}] {STAGES[stage]}" + (f" {fraction:.0%}" if fraction else ""))


class _Background(threading.Thread):
    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn, self.result, self.error = fn, None, None

    def run(self):
        try:
            self.result = self.fn()
        except Exception as e:   # reported later; the map is still made without Google
            self.error = e


def _summary(mask, feats, mpp):
    px_m2 = mpp * mpp
    counts = np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))
    classes = [{"name": n, "color": CLASS_COLORS[i], "area_m2": round(float(counts[i]) * px_m2),
                "share": round(float(counts[i]) / mask.size * 100, 1)} for i, n in enumerate(CLASS_NAMES)]
    uses, sources, roads = {}, {}, {}
    for _, p in feats:
        if p["class"] == "Building":
            u = p.get("use", "Residential")
            uses[u] = uses.get(u, 0) + 1
            s = p.get("source", "model")
            sources[s] = sources.get(s, 0) + 1
        elif p["class"] == "Road":
            t = p.get("road_type", "street")
            roads[t] = roads.get(t, 0) + p["length_m"]
    return {"classes": classes,
            "buildings": {"total": sum(uses.values()), "by_use": uses, "by_source": sources},
            "roads_m": {k: round(v) for k, v in roads.items()}}


def _category_png(mask, path):
    """Mask as a see-through colour picture (Other = transparent) for the web map."""
    lut = np.zeros((256, 4), np.uint8)
    for i, c in enumerate(CLASS_COLORS):
        lut[i] = [int(c[k:k + 2], 16) for k in (1, 3, 5)] + [0 if i == 0 else 150]
    Image.fromarray(lut[mask], "RGBA").save(path)


def make_site_map(lat, lon, name=None, size_m=config.AREA_SIZE_M, place=None, out=None,
                  model=None, device=None, progress=None):
    """Make the site map. Returns a dict with output paths, image bounds, summary and warnings.

    model / device: pass a loaded model to skip loading it (the web server keeps one in memory).
    """
    progress = progress or _print_progress
    name = name or f"{lat:.5f}_{lon:.5f}"
    place = place or config.MAP_PLACE_NAMES.get(name, f"{lat:.5f}, {lon:.5f}")
    out = Path(out) if out else config.ROOT / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    warnings, timings = [], {}

    # Best zoom Esri fully covers here (zoom 18 in Islamabad). No imagery at all -> NoImageryError now,
    # before any download starts.
    zoom = best_zoom(lat, lon, size_m)
    if zoom < config.ZOOM:
        warnings.append(f"Lower detail: satellite imagery here only goes to zoom {zoom} "
                        f"({meters_per_pixel(lat, zoom):.1f} m/px instead of "
                        f"{meters_per_pixel(lat, config.ZOOM):.1f}), small houses and huts may be missed")

    google = None
    if config.BUILDINGS_FROM_GOOGLE:
        bounds = google_bounds(lat, lon, size_m)
        if google_cache.covered(bounds):
            google = _Background(lambda: google_cache.google_csvs(bounds))
            google.run()
        else:   # new place: download in the background while the image + model run
            progress("google", 0.0)
            google = _Background(lambda: google_cache.google_csvs(
                bounds, lambda f: progress("google", f)))
            google.start()

    # OSM roads + places only need the site box: fetch them meanwhile too
    frame_info, fW, fH = site_frame(lat, lon, size_m, zoom)
    # (one query at a time: Overpass refuses a second parallel one)
    osm_bg = _Background(lambda: load_osm_roads(name, frame_info, fW, fH))
    places_bg = _Background(lambda: (osm_bg.join(), load_osm_places(name, frame_info, fW, fH))[1])
    osm_bg.start()
    places_bg.start()

    t = time.time()
    progress("image")
    img, info = get_esri_image(lat, lon, size_m=size_m, zoom=zoom,
                               progress=lambda done, total: progress("image", done / total, f"{done}/{total}"))
    H, W = img.shape[:2]
    if img.max() == 0:
        raise RuntimeError("No satellite imagery for this place.")
    Image.fromarray(img).save(out / "site_image.png")
    timings["image"] = time.time() - t

    t = time.time()
    progress("model")
    if model is None:
        from src.resources import get_device_or_cpu
        device = device or get_device_or_cpu()
        model = load_model(str(config.MAP_MODEL), device)
    probs = predict_big(model, img, device, tile=config.MAP_PREDICT_TILE, overlap=config.MAP_PREDICT_OVERLAP)
    mask = clean_mask(probs.argmax(0).astype(np.uint8), info["m_per_px"])
    del probs
    Image.fromarray(mask).save(out / "site_mask.png")
    _category_png(mask, out / "site_categories.png")
    timings["model"] = time.time() - t

    if google is not None and google.is_alive():
        progress("google", None, "waiting")   # image + model done, only the Google download left
        google.join()
    t = time.time()
    progress("vectors")
    mpp = info["m_per_px"]
    feats = vectorize(mask, info)
    osm_bg.join()
    osm = osm_bg.result or []
    if osm_bg.error:
        warnings.append(f"OpenStreetMap not reachable, road types guessed from width ({osm_bg.error})")
    add_road_types(feats, osm, mpp)
    drop_unmapped_spurs(feats, osm, mpp, W, H)
    if google is not None:
        if google.error or not google.result:
            warnings.append("Google buildings not available, buildings from our model only (lower accuracy)"
                            + (f": {google.error}" if google.error else ""))
        else:
            use_google_buildings(feats, load_google_buildings(info, W, H, google.result), mpp)
    places_bg.join()
    places = places_bg.result or []
    if places_bg.error:
        warnings.append(f"OpenStreetMap places not reachable, building use from size only ({places_bg.error})")
    add_building_use(feats, places, mpp)
    gj = out / "site.geojson"
    write_geojson(feats, info, gj)
    timings["vectors"] = time.time() - t

    t = time.time()
    progress("map")
    base = out / "site_map"
    paths = render_site_map(load_features(gj, info, W, H), info, W, H, place, base)
    paths.append(map_geojson(gj, base.with_suffix(".geojson")))
    timings["map"] = time.time() - t

    s, w, n, e = image_bounds(info, W, H)
    result = {"name": name, "place": place, "lat": lat, "lon": lon, "size_m": size_m,
              "zoom": zoom, "m_per_px": round(mpp, 3),
              "bounds": [[s, w], [n, e]], "summary": _summary(mask, feats, mpp), "warnings": warnings,
              "seconds": round(time.time() - t0, 1), "timings": {k: round(v, 1) for k, v in timings.items()},
              "files": [Path(p).name for p in paths]
              + ["site_image.png", "site_categories.png", "site.geojson"]}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result
