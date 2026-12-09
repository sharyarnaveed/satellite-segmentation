"""Phase 8: one command from a lat/lon to the site map (the pipeline lives in src/sitemap.py).

    .venv/bin/python scripts/make_site_map.py --lat 33.68956 --lon 72.81538 --name FMC
    .venv/bin/python scripts/make_site_map.py --lat 33.70 --lon 73.01            # any place

Steps: Esri image -> model -> cleaned mask -> vectors (Google + our buildings, OSM road types,
building use) -> site map. Writes outputs/{name}/site_image.png, site_mask.png, site.geojson,
site_map.png / .pdf / .geojson, result.json. Downloads are cached; the first site in a new region
downloads Google's buildings once (a few minutes), later sites there are fast.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.resources import apply_cpu_limits  # noqa: E402

apply_cpu_limits()

import argparse  # noqa: E402

from src.sitemap import make_site_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--name", help="folder name under outputs/ (default: lat_lon)")
    ap.add_argument("--size", type=float, default=config.AREA_SIZE_M, help="image side in metres")
    ap.add_argument("--place", help="place name printed on the map")
    args = ap.parse_args()
    r = make_site_map(args.lat, args.lon, args.name, args.size, args.place)
    print(f"done in {r['seconds']}s {r['timings']}")
    for w in r["warnings"]:
        print("  warning:", w)
    for f in r["files"]:
        print(f"  -> outputs/{r['name']}/{f}")


if __name__ == "__main__":
    main()
