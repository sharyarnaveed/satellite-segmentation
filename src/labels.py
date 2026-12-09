"""Building + road labels for Islamabad, and rasterizing them into base masks.

Low-resource design:
- Google Open Buildings: the 1.3 GB region file is streamed and filtered on the fly.
  Nothing big is written to disk, memory stays small, and a dropped connection
  resumes from the last byte instead of starting over.
- Roads: Overpass query per small area box (a few MB total), no country-wide PBF.
"""
import csv
import io
import json
import time
import zlib

import numpy as np
import requests
from PIL import Image, ImageDraw
from shapely import wkt

import config
from src.imagery import latlon_to_pixel


# ---------------------------------------------------------------- Google buildings
def _in_any_box(lat, lon, boxes):
    return any(s <= lat <= n and w <= lon <= e for s, w, n, e in boxes)


def stream_google_buildings(boxes, out_csv, token=config.GOOGLE_S2_TOKEN, min_conf=0.65, progress=None):
    """Stream the Google region file and keep rows whose center is inside one of `boxes`.

    boxes: list of (south, west, north, east). Writes only the kept rows to out_csv.
    progress: optional callback(fraction 0-1), called about every 10 MB (the web app's progress bar).
    """
    url = config.GOOGLE_BUILDINGS_URL.format(token=token)
    total = int(requests.head(url, timeout=30).headers["content-length"])
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)   # gzip format
    pos, buf, header, kept, seen = 0, "", None, 0, 0
    tmp = out_csv.with_suffix(".partial")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(tmp, "w", newline="") as fout:
        writer = csv.writer(fout)
        retries = 0
        while pos < total:
            try:
                r = requests.get(url, headers={"Range": f"bytes={pos}-"}, stream=True, timeout=60)
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=1 << 20):   # 1 MB at a time
                    pos += len(chunk)
                    data = decomp.decompress(chunk)
                    while decomp.eof and decomp.unused_data:       # multi-member gzip
                        rest = decomp.unused_data
                        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        data += decomp.decompress(rest)
                    buf += data.decode("utf-8", errors="replace")
                    lines = buf.split("\n")
                    buf = "" if pos >= total else lines.pop()       # keep unfinished line
                    for row in csv.reader(lines):
                        if not row:
                            continue
                        if header is None:
                            header = row
                            i_lat, i_lon, i_conf = (header.index(c) for c in
                                                    ("latitude", "longitude", "confidence"))
                            writer.writerow(header)
                            continue
                        seen += 1
                        if float(row[i_conf]) >= min_conf and \
                                _in_any_box(float(row[i_lat]), float(row[i_lon]), boxes):
                            writer.writerow(row)
                            kept += 1
                    if progress and pos // (10 << 20) != (pos - len(chunk)) // (10 << 20):
                        progress(pos / total)
                    if pos // (50 << 20) != (pos - len(chunk)) // (50 << 20):   # every 50 MB
                        print(f"  {pos / total:5.1%} streamed | rows {seen:,} | kept {kept:,}", flush=True)
                retries = 0
            except (requests.RequestException, ConnectionError) as e:
                retries += 1
                if retries > 10:
                    raise
                print(f"  connection dropped at {pos / total:.1%} ({e}); resuming...")
                time.sleep(min(60, 2 ** retries))
    tmp.rename(out_csv)
    print(f"  done: {seen:,} rows read, {kept:,} kept -> {out_csv.name}")
    return kept


def load_google_rings(csv_path, min_conf=config.GOOGLE_MIN_CONF):
    """List of outer rings [(lon, lat), ...] for buildings with confidence >= min_conf."""
    rings = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if float(row["confidence"]) < min_conf:
                continue
            g = wkt.loads(row["geometry"])
            polys = g.geoms if g.geom_type == "MultiPolygon" else [g]
            rings += [list(p.exterior.coords) for p in polys]
    return rings


# ---------------------------------------------------------------- OSM roads
def overpass(query, rounds=3):
    """Run an Overpass query. A failing server is skipped right away (the next one is tried),
    with a short pause only after every server has failed once. Returns the parsed JSON."""
    data = None
    for attempt in range(rounds):
        for url in config.OVERPASS_URLS:
            try:
                r = requests.post(url, data={"data": query}, timeout=90,
                                  headers={"User-Agent": config.USER_AGENT})
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                print(f"  Overpass {url} attempt {attempt + 1} failed: {e}")
        if data:
            break
        time.sleep(5 * (attempt + 1))
    if not data:
        raise RuntimeError("All Overpass servers failed. Try again later.")
    return data


def fetch_osm_roads(boxes, out_json):
    """Download highway ways inside `boxes` from Overpass. Saves [{id, kind, name, name_en, ref, coords}]."""
    parts = "".join(f'way["highway"]({s},{w},{n},{e});' for s, w, n, e in boxes)
    data = overpass(f"[out:json][timeout:120];({parts});out geom tags;")

    roads = []
    for el in data["elements"]:
        if el.get("type") != "way" or "geometry" not in el:
            continue
        tags = el.get("tags", {})
        roads.append({
            "id": el["id"],
            "kind": tags.get("highway", ""),
            "name": tags.get("name", ""),
            "name_en": tags.get("name:en", ""),   # many Islamabad streets have name = Urdu only
            "ref": tags.get("ref", ""),
            "coords": [(p["lon"], p["lat"]) for p in el["geometry"]],
        })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(roads))
    print(f"  saved {len(roads):,} road lines -> {out_json.name}")
    return roads


PLACE_KEYS = ["building", "amenity", "shop", "office", "landuse", "tourism", "healthcare", "craft",
              "religion", "name", "name:en"]


def fetch_osm_places(box, out_json):
    """Buildings, shops, amenities, offices and land use inside one (s, w, n, e) box, for building use.
    Saves [{id, osm_type, tags, geom}], geom = [lon, lat] for points or [[lon, lat], ...] outer rings."""
    b = "({},{},{},{})".format(*box)
    parts = "".join(f'nwr["{k}"]{b};' for k in ["building", "amenity", "shop", "office", "landuse",
                                                "tourism", "healthcare", "craft"])
    data = overpass(f"[out:json][timeout:120];({parts});out geom tags;")
    places = []
    for el in data["elements"]:
        tags = {k: v for k, v in el.get("tags", {}).items() if k in PLACE_KEYS}
        if el["type"] == "node":
            geom = [el["lon"], el["lat"]]
        elif el["type"] == "way" and len(el.get("geometry", [])) >= 4:
            geom = [[[p["lon"], p["lat"]] for p in el["geometry"]]]
        elif el["type"] == "relation":     # multipolygon: outer member ways, joined into rings later
            geom = [[[p["lon"], p["lat"]] for p in m["geometry"]] for m in el.get("members", [])
                    if m.get("role") == "outer" and m.get("geometry")]
        else:
            continue
        if geom:
            places.append({"id": el["id"], "osm_type": el["type"], "tags": tags, "geom": geom})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(places))
    print(f"  saved {len(places):,} OSM places -> {out_json.name}")
    return places


# ---------------------------------------------------------------- Base masks
def _to_px(lon, lat, info):
    x, y = latlon_to_pixel(lat, lon, info["zoom"])
    return x - info["x0"], y - info["y0"]


def _outside(pts, W, H):
    xs, ys = zip(*pts)
    return max(xs) < 0 or min(xs) > W or max(ys) < 0 or min(ys) > H


def make_base_mask(info, W, H, roads, rings):
    """Roads = 2, buildings = 1 (drawn on top), everything else = UNKNOWN."""
    mask = Image.new("L", (W, H), config.UNKNOWN)
    draw = ImageDraw.Draw(mask)
    for road in roads:
        kind = "track" if road["kind"].startswith("track") else road["kind"]
        if kind not in config.ROAD_WIDTH_M or kind in config.SKIP_ROADS:
            continue
        pts = [_to_px(lon, lat, info) for lon, lat in road["coords"]]
        if len(pts) < 2 or _outside(pts, W, H):
            continue
        width = max(1, round(config.ROAD_WIDTH_M[kind] / info["m_per_px"]))
        draw.line(pts, fill=2, width=width, joint="curve")
    for ring in rings:
        pts = [_to_px(lon, lat, info) for lon, lat in ring]
        if len(pts) < 3 or _outside(pts, W, H):
            continue
        draw.polygon(pts, fill=1)
    return np.array(mask)


def mask_overlay(img, mask):
    """Satellite image with buildings (pink) and roads (navy) blended on top."""
    out = img.astype(np.float32).copy()
    for cls, color in ((1, (231, 84, 128)), (2, (31, 42, 90))):
        m = mask == cls
        out[m] = out[m] * 0.45 + np.array(color) * 0.55
    return out.astype(np.uint8)
