"""Esri World Imagery download with Web-Mercator tile math and a local tile cache.

Missing imagery: Esri answers tiles it doesn't have with a grey "Map data not yet available" picture.
best_zoom() asks Esri's tilemap which zoom covers the whole site; get_esri_image() also checks every
tile's colour, never caches a grey one and raises NoImageryError instead of returning grey pixels.
"""
import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from PIL import Image

import config


class NoImageryError(RuntimeError):
    """Esri has no (complete) imagery for this place at the zoom asked for."""


def latlon_to_pixel(lat, lon, z):
    n = 256 * 2 ** z
    x = (lon + 180) / 360 * n
    lat_r = math.radians(lat)
    y = (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n
    return x, y


def pixel_to_latlon(x, y, z):
    n = 256 * 2 ** z
    lon = x / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


def meters_per_pixel(lat, zoom):
    return 156543.03392 * math.cos(math.radians(lat)) / 2 ** zoom


def image_bounds(info, W, H, margin_m=0.0):
    """(south, west, north, east) of an image, optionally grown by margin_m."""
    pad = margin_m / info["m_per_px"]
    z = info["zoom"]
    n, w = pixel_to_latlon(info["x0"] - pad, info["y0"] - pad, z)
    s, e = pixel_to_latlon(info["x0"] + W + pad, info["y0"] + H + pad, z)
    return s, w, n, e


def is_nodata_tile(tile):
    """True for Esri's grey "Map data not yet available" placeholder tile."""
    grey = (np.abs(tile.astype(np.int16) - config.NODATA_GREY) <= 6).all(axis=2)
    return grey.mean() > config.NODATA_TILE_SHARE


def _get_tile(session, z, x, y):
    """Return one 256x256 tile, from cache if we already have it. None if Esri has no imagery there."""
    path = config.TILE_CACHE / str(z) / str(x) / f"{y}.jpg"
    if path.exists():
        tile = np.array(Image.open(path).convert("RGB"))
        if not is_nodata_tile(tile):
            return tile
        path.unlink()                  # placeholder cached by an older version: drop it
        return None
    for attempt in range(5):
        try:
            r = session.get(config.ESRI_URL.format(z=z, y=y, x=x), timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            break
        except Exception as e:
            if attempt == 4:
                raise RuntimeError(f"tile {z}/{x}/{y} failed: {e}")
            time.sleep(2 ** attempt)
    time.sleep(config.REQUEST_DELAY_S)
    tile = np.array(img)
    if is_nodata_tile(tile):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return tile


_local = threading.local()


def _session():
    """One HTTP session per download thread (sessions are not shared between threads)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = config.USER_AGENT
    return _local.session


def pixel_box(lat, lon, size_m, zoom):
    """(x0, y0, x1, y1) global pixel box of a size_m square around (lat, lon) at this zoom."""
    half = size_m / 2 / meters_per_pixel(lat, zoom)
    cx, cy = latlon_to_pixel(lat, lon, zoom)
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def tile_box(lat, lon, size_m, zoom):
    """(tx0, ty0, tx1, ty1) tiles (inclusive) that the site needs at this zoom."""
    x0, y0, x1, y1 = pixel_box(lat, lon, size_m, zoom)
    return x0 // 256, y0 // 256, x1 // 256, y1 // 256


def coverage(lat, lon, size_m, zoom):
    """Share (0-1) of the site's tiles Esri has real imagery for, from Esri's tilemap.

    None if the tilemap service can't be reached (the download check still catches grey tiles).
    """
    tx0, ty0, tx1, ty1 = tile_box(lat, lon, size_m, zoom)
    have = total = 0
    try:
        for by in range(ty0, ty1 + 1, 32):          # the service answers at most 32 x 32 tiles at once
            for bx in range(tx0, tx1 + 1, 32):
                h, w = min(32, ty1 + 1 - by), min(32, tx1 + 1 - bx)
                r = _session().get(config.ESRI_TILEMAP_URL.format(z=zoom, y=by, x=bx, h=h, w=w), timeout=30)
                r.raise_for_status()
                data = r.json()["data"]
                have += sum(data[:h * w])
                total += h * w
    except Exception:
        return None
    return have / total


def best_zoom(lat, lon, size_m, zoom=config.ZOOM, min_zoom=config.MIN_ZOOM):
    """Highest zoom <= `zoom` (down to min_zoom) where Esri covers the whole site.

    Returns `zoom` if the tilemap can't be reached. Raises NoImageryError if no zoom covers it.
    """
    for z in range(zoom, min_zoom - 1, -1):
        c = coverage(lat, lon, size_m, z)
        if c is None:
            return zoom
        if c >= 1.0:
            return z
    raise NoImageryError(f"No satellite imagery for this place (Esri has no full coverage at zoom "
                         f"{min_zoom}-{zoom}). Try another place or a smaller area.")


def get_esri_image(lat, lon, size_m=1000, zoom=18, progress=None, workers=config.ESRI_WORKERS):
    """Square image of size_m around (lat, lon). Returns (rgb array, info dict).

    Tiles are fetched `workers` at a time (cached tiles are instant).
    progress(done, total) is called after each tile, from this (the calling) thread.
    Raises NoImageryError if Esri has no imagery for any of the tiles (use best_zoom() first).
    """
    m_per_px = meters_per_pixel(lat, zoom)
    x0, y0, x1, y1 = pixel_box(lat, lon, size_m, zoom)
    tx0, ty0, tx1, ty1 = x0 // 256, y0 // 256, x1 // 256, y1 // 256
    canvas = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
    tiles = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    if progress:
        progress(0, len(tiles))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(lambda t: _get_tile(_session(), zoom, *t), t): t for t in tiles}
        missing = 0
        try:
            for n, fut in enumerate(as_completed(futures), 1):
                tx, ty = futures[fut]
                tile = fut.result()
                if tile is None:
                    missing += 1
                else:
                    canvas[(ty - ty0) * 256:(ty - ty0 + 1) * 256,
                           (tx - tx0) * 256:(tx - tx0 + 1) * 256] = tile
                if progress:
                    progress(n, len(tiles))
        except Exception:
            for f in futures:            # one tile failed for good: don't start the rest
                f.cancel()
            raise
    if missing:
        raise NoImageryError(f"No satellite imagery for {missing} of {len(tiles)} image tiles at zoom {zoom} "
                             f"(Esri sends 'Map data not yet available' there).")
    crop = canvas[y0 - ty0 * 256: y1 - ty0 * 256, x0 - tx0 * 256: x1 - tx0 * 256]
    info = {"zoom": zoom, "x0": x0, "y0": y0, "m_per_px": m_per_px, "center": [lat, lon]}
    return crop, info
