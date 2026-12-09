"""Esri World Imagery download with Web-Mercator tile math and a local tile cache."""
import io
import math
import time

import numpy as np
import requests
from PIL import Image

import config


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


def _get_tile(session, z, x, y):
    """Return one 256x256 tile, from cache if we already have it."""
    path = config.TILE_CACHE / str(z) / str(x) / f"{y}.jpg"
    if path.exists():
        return np.array(Image.open(path).convert("RGB"))
    for attempt in range(5):
        try:
            r = session.get(config.ESRI_URL.format(z=z, y=y, x=x), timeout=30)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            break
        except Exception as e:
            if attempt == 4:
                raise RuntimeError(f"tile {z}/{x}/{y} failed: {e}")
            time.sleep(2 ** attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    time.sleep(config.REQUEST_DELAY_S)
    return np.array(img)


def get_esri_image(lat, lon, size_m=1000, zoom=18):
    """Square image of size_m around (lat, lon). Returns (rgb array, info dict)."""
    m_per_px = meters_per_pixel(lat, zoom)
    half = size_m / 2 / m_per_px
    cx, cy = latlon_to_pixel(lat, lon, zoom)
    x0, y0, x1, y1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    tx0, ty0, tx1, ty1 = x0 // 256, y0 // 256, x1 // 256, y1 // 256
    canvas = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
    with requests.Session() as s:
        s.headers["User-Agent"] = config.USER_AGENT
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                canvas[(ty - ty0) * 256:(ty - ty0 + 1) * 256,
                       (tx - tx0) * 256:(tx - tx0 + 1) * 256] = _get_tile(s, zoom, tx, ty)
    crop = canvas[y0 - ty0 * 256: y1 - ty0 * 256, x0 - tx0 * 256: x1 - tx0 * 256]
    info = {"zoom": zoom, "x0": x0, "y0": y0, "m_per_px": m_per_px, "center": [lat, lon]}
    return crop, info
