"""Google Open Buildings for any place, downloaded once per region.

Google ships one 1.3 GB file per S2 level-4 cell (`38d` = Islamabad / Rawalpindi). Streaming it takes
a few minutes, so the first site in a region keeps every building in a GOOGLE_REGION_KM box around it,
split into small grid files (GOOGLE_GRID_DEG). Any later site inside that box reads only the few grid
files it touches: no download, well under a second.

    covered(bounds)            -> True if no download is needed
    google_csvs(bounds, prog)  -> CSV paths with the buildings in bounds (downloads the region if needed)
"""
import csv
import json
import math
import shutil
from pathlib import Path

from PIL import Image

import config
from src.imagery import image_bounds
from src.labels import stream_google_buildings

REGIONS = config.ISB_FOOTPRINTS / "google_regions"
INDEX = REGIONS / "regions.json"
_FIELDS = ["latitude", "longitude", "area_in_meters", "confidence", "geometry"]


def s2_token(lat, lon):
    """Token of the S2 level-4 cell (= Google's file name) that holds (lat, lon)."""
    import s2sphere
    return s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(lat, lon)).parent(4).to_token()


def _inside(inner, outer):
    s, w, n, e = inner
    S, W, N, E = outer
    return S <= s and W <= w and n <= N and e <= E


def _training_areas():
    """Our 7 training / test areas share footprints/google_buildings.csv (image box + LABEL_MARGIN_M)."""
    out = []
    for area in config.AREAS:
        info_path = config.ISB_IMAGES / f"{area}.json"
        png = config.ISB_IMAGES / f"{area}.png"
        if not (info_path.exists() and png.exists()):
            continue
        info = json.loads(info_path.read_text())
        W, H = Image.open(png).size
        out.append({"box": list(image_bounds(info, W, H, config.LABEL_MARGIN_M)),
                    "csv": str(config.ISB_FOOTPRINTS / "google_buildings.csv")})
    return out


def _regions():
    return json.loads(INDEX.read_text()) if INDEX.exists() else []


def _find(bounds):
    for a in _training_areas():
        if _inside(bounds, a["box"]):
            return [Path(a["csv"])]
    for r in _regions():
        if _inside(bounds, r["box"]):
            return _grid_files(Path(r["dir"]), bounds)
    return None


def covered(bounds):
    """True if Google buildings for `bounds` (s, w, n, e) are already on disk."""
    return _find(bounds) is not None


def _cell(lat, lon):
    g = config.GOOGLE_GRID_DEG
    return math.floor(lat / g), math.floor(lon / g)


def _grid_files(folder, bounds):
    s, w, n, e = bounds
    (i0, j0), (i1, j1) = _cell(s, w), _cell(n, e)
    return [p for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)
            if (p := folder / f"{i}_{j}.csv").exists()]


def _region_box(lat, lon):
    half = config.GOOGLE_REGION_KM * 1000 / 2
    dlat = half / 111_320
    dlon = half / (111_320 * math.cos(math.radians(lat)))
    return [lat - dlat, lon - dlon, lat + dlat, lon + dlon]


def _split_to_grid(src_csv, folder):
    """One big CSV -> folder/{i}_{j}.csv by building centre (few files open at a time)."""
    folder.mkdir(parents=True, exist_ok=True)
    writers, files = {}, {}
    try:
        with open(src_csv) as f:
            for row in csv.DictReader(f):
                key = _cell(float(row["latitude"]), float(row["longitude"]))
                if key not in writers:
                    fh = open(folder / f"{key[0]}_{key[1]}.csv", "w", newline="")
                    files[key] = fh
                    writers[key] = csv.DictWriter(fh, _FIELDS, extrasaction="ignore")
                    writers[key].writeheader()
                writers[key].writerow(row)
    finally:
        for fh in files.values():
            fh.close()


def download_region(lat, lon, progress=None):
    """Stream Google's file(s) once and keep every building in a GOOGLE_REGION_KM box around (lat, lon).

    progress: callback(fraction 0-1). A box that crosses into a neighbouring S2 cell streams both files.
    """
    box = _region_box(lat, lon)
    s, w, n, e = box
    tokens = sorted({s2_token(a, b) for a in (s, lat, n) for b in (w, lon, e)})
    name = f"{lat:.3f}_{lon:.3f}"
    folder = REGIONS / name
    tmp = REGIONS / f"{name}.csv"
    REGIONS.mkdir(parents=True, exist_ok=True)
    try:
        parts = []
        for k, tok in enumerate(tokens):
            part = REGIONS / f"{name}_{tok}.csv"
            step = (lambda f, k=k: progress((k + f) / len(tokens))) if progress else None
            stream_google_buildings([tuple(box)], part, token=tok, progress=step)
            parts.append(part)
        with open(tmp, "w", newline="") as out:   # join the parts (one header)
            wr = csv.DictWriter(out, _FIELDS, extrasaction="ignore")
            wr.writeheader()
            for part in parts:
                with open(part) as f:
                    for row in csv.DictReader(f):
                        wr.writerow(row)
        if folder.exists():
            shutil.rmtree(folder)
        _split_to_grid(tmp, folder)
    finally:
        for p in [tmp, *REGIONS.glob(f"{name}_*.csv"), *REGIONS.glob(f"{name}_*.partial")]:
            p.unlink(missing_ok=True)
    regions = [r for r in _regions() if r["dir"] != str(folder)]
    regions.append({"box": box, "dir": str(folder), "tokens": tokens})
    INDEX.write_text(json.dumps(regions, indent=1))
    if progress:
        progress(1.0)


def google_csvs(bounds, progress=None):
    """CSV files holding Google buildings for `bounds`; downloads the region the first time."""
    found = _find(bounds)
    if found is None:
        s, w, n, e = bounds
        download_region((s + n) / 2, (w + e) / 2, progress)
        found = _find(bounds) or []
    return found
