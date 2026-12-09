"""Phase 7: map attributes for our vectors, taken from OSM where possible.

Building layer: Google Open Buildings outlines, plus our model's buildings only where Google has none
(see use_google_buildings).

Building use: see add_building_use (OSM outlines / points, then land use, then a size rule).

Road types: each of our road lines is matched to the OSM road it runs along (close + same direction
for most of its length) and takes its highway type, name and id. Unmatched lines get a type from
their measured width; unmatched gap bridges take the type of the roads they connect (the less important one:
a street bridged into a main road stays a street).
"""
import csv
import json
from collections import Counter

import numpy as np
import shapely
from shapely import wkt
from shapely.geometry import LineString, Point, box
from shapely.ops import polygonize, unary_union

import config
from src.imagery import image_bounds, latlon_to_pixel
from src.labels import fetch_osm_places, fetch_osm_roads


def load_osm_roads(area, info, W, H):
    """OSM roads around one area (cached in footprints/osm_roads_{area}.json), as pixel lines."""
    path = config.ISB_FOOTPRINTS / f"osm_roads_{area}.json"
    if not path.exists():
        fetch_osm_roads([image_bounds(info, W, H, config.LABEL_MARGIN_M)], path)
    out = []
    for r in json.loads(path.read_text()):
        if len(r["coords"]) < 2:
            continue
        pts = [latlon_to_pixel(lat, lon, info["zoom"]) for lon, lat in r["coords"]]
        out.append((LineString([(x - info["x0"], y - info["y0"]) for x, y in pts]), r))
    return out


def _csv_rows(paths):
    for path in paths:
        with open(path) as f:
            yield from csv.DictReader(f)


def load_google_buildings(info, W, H, csv_path=config.ISB_FOOTPRINTS / "google_buildings.csv"):
    """Google Open Buildings in the image (confidence >= GOOGLE_MIN_CONF), as [(pixel polygon, confidence)],
    clipped to the image frame. csv_path: one path or a list of paths (grid files from src/google_cache)."""
    s, w, n, e = image_bounds(info, W, H, config.LABEL_MARGIN_M)
    frame = box(0, 0, W, H)
    out = []
    paths = csv_path if isinstance(csv_path, (list, tuple)) else [csv_path]
    for row in _csv_rows(paths):
        conf = float(row["confidence"])
        if conf < config.GOOGLE_MIN_CONF or not (s <= float(row["latitude"]) <= n
                                                 and w <= float(row["longitude"]) <= e):
            continue
        g = wkt.loads(row["geometry"])
        for q in getattr(g, "geoms", [g]):
            pts = [latlon_to_pixel(lat, lon, info["zoom"]) for lon, lat in q.exterior.coords]
            q = shapely.Polygon([(x - info["x0"], y - info["y0"]) for x, y in pts])
            if q.intersects(frame):
                out.append((q if q.within(frame) else q.intersection(frame), conf))
    return out


def use_google_buildings(feats, google, mpp):
    """Replaces our Building features (in place) with Google's outlines, keeping ours only where Google has
    none: less than GOOGLE_KEEP_OVERLAP of our building covered by Google (mostly houses built after
    Google's imagery). A kept building is trimmed where it touches a Google one; pieces under
    GOOGLE_KEEP_MIN_M2 are dropped. Adds `source` (google / model) and `confidence` (Google only).
    Returns (n Google, n ours kept)."""
    gpolys = [g for g, _ in google]
    gunion = unary_union(gpolys) if gpolys else shapely.Polygon()
    keep = []
    for g, p in feats:
        if p["class"] != "Building":
            continue
        if g.intersection(gunion).area >= config.GOOGLE_KEEP_OVERLAP * g.area:
            continue
        g = g.difference(gunion)
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and q.area * mpp * mpp >= config.GOOGLE_KEEP_MIN_M2:
                keep.append((q, {"class": "Building", "area_m2": round(q.area * mpp * mpp, 1), "source": "model"}))
    feats[:] = [f for f in feats if f[1]["class"] != "Building"]
    for g, conf in google:
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and not q.is_empty:
                feats.append((q, {"class": "Building", "area_m2": round(q.area * mpp * mpp, 1),
                                  "source": "google", "confidence": round(conf, 3)}))
    feats.extend(keep)
    return len(google), len(keep)


def _direction(line, d, step):
    a, b = line.interpolate(max(d - step, 0)), line.interpolate(min(d + step, line.length))
    return np.arctan2(b.y - a.y, b.x - a.x)


def _angle_diff(a, b):
    """Difference between two undirected directions, 0..pi/2."""
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


def match_osm(line, width_m, osm, tree, mpp):
    """Index of the OSM road covering most of `line` (None if under ROAD_MATCH_SHARE)."""
    tol = max(config.ROAD_MATCH_M, width_m / 2 + 4) / mpp
    max_ang = np.radians(config.ROAD_MATCH_ANGLE)
    step = 2 / mpp                                    # sample every 2 m
    ds = np.arange(step / 2, line.length, step) if line.length > step else [line.length / 2]
    votes = Counter()
    for d in ds:
        pt = line.interpolate(d)
        here = _direction(line, d, step)
        best = None
        for i in tree.query(pt, predicate="dwithin", distance=tol):
            og = osm[i][0]
            if _angle_diff(here, _direction(og, og.project(pt), step)) > max_ang:
                continue
            dist = og.distance(pt)
            if best is None or dist < best[0]:
                best = (dist, i)
        if best:
            votes[best[1]] += 1
    if votes:
        i, n = votes.most_common(1)[0]
        if n >= config.ROAD_MATCH_SHARE * len(ds):
            return i
    return None


def type_from_width(width_m, length_m):
    if (width_m >= config.ROAD_MAIN_MIN_M and length_m >= config.ROAD_MAIN_MIN_LEN_M
            and length_m >= 3 * width_m):
        return "main"
    if width_m < config.ROAD_FOOTPATH_MAX_M:
        return "footpath"
    return "street"


def display_name(r):
    """English name if OSM has one, else the plain name, else the ref (e.g. MR-11)."""
    return r.get("name_en") or r.get("name") or r.get("ref") or ""


def add_road_types(feats, osm, mpp):
    """Adds road_type, name, osm_highway, osm_id, type_from to the Road features (in place)."""
    tree = shapely.STRtree([g for g, _ in osm])
    roads = [(g, p) for g, p in feats if p["class"] == "Road"]
    for g, p in roads:
        i = match_osm(g, p["width_m"], osm, tree, mpp)
        if i is not None:
            r = osm[i][1]
            kind = r["kind"]
            p.update(road_type=config.OSM_ROAD_TYPE.get(kind, "street"), name=display_name(r),
                     osm_highway=kind, osm_id=r["id"], type_from="osm")
        elif not p["gap_bridge"]:
            p.update(road_type=type_from_width(p["width_m"], p["length_m"]), name="", osm_highway="", osm_id=None,
                     type_from="width")
    # Unmatched gap bridges: least important type among the lines they touch
    rank = {t: k for k, t in enumerate(config.ROAD_TYPES)}
    typed = [(g, p) for g, p in roads if "road_type" in p]
    for g, p in roads:
        if "road_type" in p:
            continue
        near = [q for h, q in typed if h.distance(g) < 2]
        t = max((q["road_type"] for q in near), key=rank.get, default=type_from_width(p["width_m"], p["length_m"]))
        p.update(road_type=t, name="", osm_highway="", osm_id=None,
                 type_from="neighbour" if near else "width")
    return feats


def drop_unmapped_spurs(feats, osm, mpp, W, H):
    """Remove short dead-end road lines that match no OSM road and end off any OSM road, where OSM
    has roads nearby (bulges in leafy sectors). Gap bridges left hanging free at both ends go too. Returns feats."""
    if not osm:
        return feats
    osm_tree = shapely.STRtree([g for g, _ in osm])
    edge = config.ROAD_EDGE_M / mpp

    def free_ends(g, others):
        return [pt for pt in (g.coords[0], g.coords[-1])
                if not any(o.distance(Point(pt)) < 1 for o in others)]

    for _ in range(2):
        roads = [(g, p) for g, p in feats if p["class"] == "Road"]
        tree = shapely.STRtree([g for g, _ in roads])
        drop = set()
        for k, (g, p) in enumerate(roads):
            near = [roads[j][0] for j in tree.query(g, predicate="dwithin", distance=1) if j != k]
            free = free_ends(g, near)
            if p["gap_bridge"]:
                if len(free) == 2:
                    drop.add(id(g))
                continue
            if (len(free) == 1 and p["type_from"] != "osm" and p["length_m"] < config.ROAD_UNMAPPED_SPUR_M
                    and min(free[0][0], free[0][1], W - free[0][0], H - free[0][1]) > edge
                    and len(osm_tree.query(g, predicate="dwithin", distance=config.ROAD_OSM_NEARBY_M / mpp))
                    and not len(osm_tree.query(Point(free[0]), predicate="dwithin",
                                               distance=config.ROAD_SPUR_TIP_M / mpp))):
                drop.add(id(g))
        if not drop:
            break
        feats[:] = [(g, p) for g, p in feats if id(g) not in drop]
    return feats


# ---- Building use ---------------------------------------------------------------
def osm_use(tags):
    """Building use from OSM tags (None if the tags say nothing about use)."""
    found = [use for use in config.BUILDING_USES
             for key, values in config.OSM_USE[use].items()
             if key in tags and ("*" in values or tags[key] in values)]
    if not found:
        return None
    non_res = [u for u in found if u != "Residential"]     # e.g. building=house + shop=* -> Commercial
    return non_res[0] if non_res else found[0]


def load_osm_places(area, info, W, H):
    """OSM places around one area (cached in footprints/osm_places_{area}.json) as
    [(pixel geometry, tags, use)], only those whose tags give a use."""
    path = config.ISB_FOOTPRINTS / f"osm_places_{area}.json"
    if not path.exists():
        fetch_osm_places(image_bounds(info, W, H, config.LABEL_MARGIN_M), path)

    def px(lon, lat):
        x, y = latlon_to_pixel(lat, lon, info["zoom"])
        return x - info["x0"], y - info["y0"]

    out = []
    for pl in json.loads(path.read_text()):
        use = osm_use(pl["tags"])
        if use is None:
            continue
        if pl["osm_type"] == "node":
            g = Point(px(*pl["geom"]))
        else:
            lines = [LineString([px(*c) for c in ring]) for ring in pl["geom"] if len(ring) >= 2]
            g = unary_union(list(polygonize(unary_union(lines))))   # joins relation pieces into rings
            if g.is_empty:
                continue
        out.append((g, pl["tags"], use))
    return out


def _pick(uses):
    """Most common non-Residential use (ties by BUILDING_USES order), else Residential."""
    c = Counter(u for u in uses if u != "Residential")
    if not c:
        return "Residential" if uses else None
    return min(c, key=lambda u: (-c[u], config.BUILDING_USES.index(u)))


def add_building_use(feats, places, mpp):
    """Adds use, use_from (osm / osm_landuse / rule / default) and name to Building features (in place).
    1. OSM outlines (not land use) overlapping the building, or OSM points on / next to it
       (points alone need 1 per USE_POINT_PER_M2 of building, so a single shop can't claim a merged block)
    2. else the OSM land-use area the building's centre falls in
    3. else rule: big building next to a main road = Commercial ("big" counts the whole group of
       touching buildings: Google outlines split a plaza into separate shop units)
    4. else Residential"""
    def is_landuse(t):                                 # land-use-only areas (whole blocks)
        return "landuse" in t and not any(k in t for k in config.OSM_USE["Commercial"] if k != "landuse") \
            and "building" not in t and "amenity" not in t
    direct = [x for x in places if x[0].geom_type == "Point" or not is_landuse(x[1])]
    landuse = [x for x in places if x[0].geom_type != "Point" and is_landuse(x[1])]
    tree_d = shapely.STRtree([g for g, _, _ in direct]) if direct else None
    tree_l = shapely.STRtree([g for g, _, _ in landuse]) if landuse else None
    main = unary_union([g for g, p in feats if p["class"] == "Road" and p.get("road_type") == "main"])
    buf = config.USE_POINT_BUFFER_M / mpp
    # area of each group of touching buildings (gap < USE_RULE_GROUP_GAP_M)
    bl = [(g, p) for g, p in feats if p["class"] == "Building"]
    group_m2 = {}
    if bl:
        half = config.USE_RULE_GROUP_GAP_M / 2 / mpp
        comps = list(getattr(u := unary_union([g.buffer(half) for g, _ in bl]), "geoms", [u]))
        tree_c = shapely.STRtree(comps)
        member = [int(tree_c.query(g.representative_point(), predicate="within")[0]) for g, _ in bl]
        tot = Counter()
        for (_, p), c in zip(bl, member):
            tot[c] += p["area_m2"]
        group_m2 = {id(p): tot[c] for (_, p), c in zip(bl, member)}
    for g, p in feats:
        if p["class"] != "Building":
            continue
        pts, outl = [], []                         # (use, name) from OSM points / outlines
        if tree_d is not None:
            for i in tree_d.query(g.buffer(buf)):
                og, tags, use = direct[i]
                name = tags.get("name:en") or tags.get("name", "")
                if og.geom_type == "Point":
                    if og.distance(g) <= buf:
                        pts.append((use, name))
                elif og.intersection(g).area >= config.USE_OVERLAP * min(g.area, og.area):
                    outl.append((use, name))
        # Points alone on a big (merged) building: one shop doesn't make a whole block commercial
        if not outl and len(pts) < p["area_m2"] / config.USE_POINT_PER_M2:
            pts = []
        uses = [u for u, _ in outl + pts]
        names = [n for _, n in outl + pts]
        use, src = _pick(uses), "osm"
        if use is None and tree_l is not None:
            c = g.representative_point()
            use, src = _pick([landuse[i][2] for i in tree_l.query(c, predicate="within")]), "osm_landuse"
        if use is None and group_m2[id(p)] >= config.USE_RULE_COMMERCIAL_M2 and not main.is_empty \
                and g.distance(main) * mpp <= config.USE_RULE_MAIN_ROAD_M:
            use, src = "Commercial", "rule"
        if use is None:
            use, src = "Residential", "default"
        p.update(use=use, use_from=src, name=next((n for n in names if n), ""))
    return feats
