"""Phase 6, step 2: cleaned class mask -> polygons (areas) + centre lines (roads) -> GeoJSON.

Pixel coordinates use x = column, y = row, with pixel (c, r) covering [c, c+1] x [r, r+1].
Geo coordinates: Web Mercator, image pixel (x, y) = global pixel (x0 + x, y0 + y) at the image zoom.
"""
import json
from collections import Counter

import cv2
import numpy as np
import shapely
from scipy import ndimage
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge, nearest_points
from skimage.morphology import h_maxima, skeletonize
from skimage.segmentation import watershed

import config
from src.classes import CLASS_NAMES
from src.postprocess import disk

AREA_CLASSES = ["Building", "Forest", "Grass", "Vacant", "Water"]
ROAD = CLASS_NAMES.index("Road")
BUILDING = CLASS_NAMES.index("Building")


# ---- Areas -------------------------------------------------------------------
def mask_to_polygons(binary, simplify_px):
    """Outlines of a binary mask as shapely Polygons (with holes), in pixel coordinates."""
    contours, hier = cv2.findContours(binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    polys = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1 or len(c) < 3:        # holes are added to their parent below
            continue
        holes, j = [], hier[i][2]
        while j != -1:
            if len(contours[j]) >= 3:
                holes.append(contours[j][:, 0, :] + 0.5)
            j = hier[j][0]
        # contours run through boundary pixel centres: grow by half a pixel to the true edge
        p = Polygon(c[:, 0, :] + 0.5, holes).buffer(0).buffer(0.5, join_style="mitre")
        p = p.simplify(simplify_px, preserve_topology=True)
        polys += [g for g in getattr(p, "geoms", [p]) if not g.is_empty and g.area > 1]
    return polys


# ---- Buildings: split at necks, square the outlines ---------------------------------
def split_buildings(b, neck_px):
    """Label building blobs; blobs joined by a narrow neck get separate labels (watershed)."""
    if neck_px <= 0:
        return ndimage.label(b)[0]
    dist = ndimage.distance_transform_edt(b)
    markers = ndimage.label(h_maxima(dist, neck_px))[0]
    return watershed(-dist, markers, mask=b)


def main_angle(poly):
    """Main direction of a shape (radians, mod 90 deg), from its length-weighted edges."""
    xy = np.asarray(poly.exterior.coords)
    d = np.diff(xy, axis=0)
    w, a = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    return 0.25 * np.arctan2((w * np.sin(4 * a)).sum(), (w * np.cos(4 * a)).sum())


def _orthogonal_ring(xy, step_px):
    """Axis-aligned version of a closed ring (already rotated to its main direction).
    Each edge becomes horizontal or vertical; runs of the same kind are merged and placed at
    their length-weighted mean; runs shorter than step_px are dropped (small jogs)."""
    d = np.diff(np.vstack([xy, xy[:1]]), axis=0)
    runs = []                                      # [is_horizontal, length, weighted coordinate sum]
    for (x, y), (dx, dy) in zip(xy, d):
        L = np.hypot(dx, dy)
        if L == 0:
            continue
        h = abs(dx) >= abs(dy)
        coord = (y + dy / 2) if h else (x + dx / 2)
        if runs and runs[-1][0] == h:
            runs[-1][1] += L
            runs[-1][2] += L * coord
        else:
            runs.append([h, L, L * coord])
    changed = True
    while changed and len(runs) > 4:
        changed = False
        if runs[0][0] == runs[-1][0]:              # close the ring: first and last run are one
            runs[0][1] += runs[-1][1]
            runs[0][2] += runs[-1][2]
            runs.pop()
            changed = True
        k = int(np.argmin([r[1] for r in runs]))
        if runs[k][1] < step_px and len(runs) > 4:
            runs.pop(k)                           # its two neighbours now run the same way: merge
            i = k % len(runs)
            j = (k - 1) % len(runs)
            if runs[i][0] == runs[j][0] and i != j:
                runs[j][1] += runs[i][1]
                runs[j][2] += runs[i][2]
                runs.pop(i)
            changed = True
    if runs and runs[0][0] == runs[-1][0]:
        runs[0][1] += runs[-1][1]
        runs[0][2] += runs[-1][2]
        runs.pop()
    if len(runs) < 4 or len(runs) % 2:
        return None
    val = [r[2] / r[1] for r in runs]
    pts = []
    for i in range(len(runs)):
        j = (i + 1) % len(runs)
        pts.append((val[j], val[i]) if runs[i][0] else (val[i], val[j]))   # (x, y)
    return np.array(pts)


def square_polygon(poly, step_px, rect_fill):
    """Right-angled version of a blobby outline (rotated to its main direction).
    Nearly rectangular shapes become their rotated rectangle."""
    rect = poly.minimum_rotated_rectangle
    if rect.area == 0 or poly.area / rect.area >= rect_fill:
        return rect
    ang = np.degrees(main_angle(poly))
    c = poly.centroid
    r = affinity.rotate(poly, -ang, origin=c).simplify(step_px / 2)
    pts = _orthogonal_ring(np.asarray(r.exterior.coords)[:-1], step_px)
    if pts is None:
        return rect
    sq = Polygon(pts).buffer(0)
    sq = max(getattr(sq, "geoms", [sq]), key=lambda g: g.area) if not sq.is_empty else None
    if sq is None or not 0.7 <= sq.area / poly.area <= 1.3:   # went wrong: keep the safe rectangle
        return rect
    return affinity.rotate(sq, ang, origin=c)


def building_polygons(mask, m_per_px):
    labels = split_buildings(mask == BUILDING, config.BUILDING_SPLIT_NECK_M / m_per_px)
    out = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        box = tuple(slice(max(a.start - 1, 0), a.stop + 1) for a in box)
        for poly in mask_to_polygons(labels[box] == i, config.VEC_SIMPLIFY_M["Building"] / m_per_px):
            poly = affinity.translate(poly, box[1].start, box[0].start)
            if config.BUILDING_SQUARE:
                poly = square_polygon(poly, config.BUILDING_STEP_M / m_per_px, config.BUILDING_RECT_FILL)
            out.append(poly)
    return out


# ---- Road centre lines ---------------------------------------------------------
def _neighbours(p, pts):
    """8-neighbours, but a diagonal only if no orthogonal step already reaches it
    (avoids fake junctions on staircase skeletons)."""
    r, c = p
    out = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (r + dr, c + dc) in pts]
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        q = (r + dr, c + dc)
        if q in pts and (r + dr, c) not in pts and (r, c + dc) not in pts:
            out.append(q)
    return out


def trace_skeleton(sk):
    """Skeleton pixels -> list of pixel paths between endpoints / junctions (+ closed loops)."""
    pts = set(zip(*map(np.ndarray.tolist, np.nonzero(sk))))
    nb = {p: _neighbours(p, pts) for p in pts}
    key = {p for p, n in nb.items() if len(n) != 2}
    used, paths = set(), []

    def walk(start, nxt):
        path, prev, cur = [start, nxt], start, nxt
        used.add(frozenset((start, nxt)))
        while cur not in key:
            step = [q for q in nb[cur] if q != prev and frozenset((cur, q)) not in used]
            if not step:
                break
            used.add(frozenset((cur, step[0])))
            path.append(step[0])
            prev, cur = cur, step[0]
        return path

    for k in key:
        for n in nb[k]:
            if frozenset((k, n)) not in used:
                paths.append(walk(k, n))
    seen = {p for path in paths for p in path}
    for p in pts - seen:                            # loops with no junction at all
        if p not in seen and nb[p]:
            key.add(p)
            loop = walk(p, nb[p][0])
            key.discard(p)
            seen.update(loop)
            paths.append(loop)
    return [p for p in paths if len(p) >= 2]


def _free_ends(lines):
    """Endpoints that no other line touches."""
    count = Counter()
    for ln in lines:
        for pt in (ln.coords[0], ln.coords[-1]):
            count[(round(pt[0], 1), round(pt[1], 1))] += 1
    return lambda pt: count[(round(pt[0], 1), round(pt[1], 1))] == 1


def _width_px(line, dist):
    """Road width along a line = 2 x median distance-to-edge at its pixels."""
    xy = np.asarray(line.coords)
    c = np.clip(xy[:, 0].astype(int), 0, dist.shape[1] - 1)
    r = np.clip(xy[:, 1].astype(int), 0, dist.shape[0] - 1)
    return 2 * float(np.median(dist[r, c]))


def prune_spurs(lines, dist, spur_px):
    """Cut short dead-end branches (thinning leaves them at wide roads and corners)."""
    for _ in range(3):
        free = _free_ends(lines)
        keep = []
        for ln in lines:
            ends_free = free(ln.coords[0]) + free(ln.coords[-1])
            if ends_free == 1 and ln.length < max(spur_px, _width_px(ln, dist)):
                continue
            keep.append(ln)
        merged = linemerge(keep) if keep else None
        new = list(getattr(merged, "geoms", [merged])) if merged is not None and not merged.is_empty else []
        if len(new) == len(lines):
            return new
        lines = new
    return lines


def _through_buildings(a, b, mask):
    n = max(int(np.hypot(*(b - a))), 2)
    rr = np.clip(np.linspace(a[1], b[1], n).astype(int), 0, mask.shape[0] - 1)
    cc = np.clip(np.linspace(a[0], b[0], n).astype(int), 0, mask.shape[1] - 1)
    return (mask[rr, cc] == BUILDING).mean() > 0.2


def _end_dirs(lines, free):
    """(line index, end point, outward unit direction) for every free road end."""
    out = []
    for i, ln in enumerate(lines):
        xy = np.asarray(ln.coords)
        if ln.length < 3:
            continue
        for end, back in ((xy[0], xy[min(8, len(xy) - 1)]), (xy[-1], xy[max(-9, -len(xy))])):
            d = end - back
            if free(tuple(end)) and np.linalg.norm(d) > 0:
                out.append((i, end, d / np.linalg.norm(d)))
    return out


def bridge_long_gaps(lines, mask, gap_px, max_angle):
    """Join two free road ends that face each other across a longer gap (broken straight streets)."""
    ends = _end_dirs(lines, _free_ends(lines))
    used, bridges = set(), []
    pairs = []
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            (i, p, d), (j, q, e) = ends[a], ends[b]
            v = q - p
            dist = np.linalg.norm(v)
            if i == j or dist == 0 or dist > gap_px:
                continue
            ang1 = np.degrees(np.arccos(np.clip(v @ d / dist, -1, 1)))
            ang2 = np.degrees(np.arccos(np.clip(-v @ e / dist, -1, 1)))
            if ang1 <= max_angle and ang2 <= max_angle and not _through_buildings(p, q, mask):
                pairs.append((dist, a, b))
    for dist, a, b in sorted(pairs):            # closest pairs first, each end used once
        if a in used or b in used:
            continue
        used.update((a, b))
        bridges.append(LineString([ends[a][1], ends[b][1]]))
    return bridges


def bridge_gaps(lines, mask, gap_px, max_angle):
    """Join a free road end to the nearest other road straight ahead, if the gap is short and
    the bridge does not run through buildings. Returns the bridge lines."""
    free = _free_ends(lines)
    tree = shapely.STRtree(lines)
    bridges = []
    for i, ln in enumerate(lines):
        xy = np.asarray(ln.coords)
        for end, back in ((xy[0], xy[min(8, len(xy) - 1)]), (xy[-1], xy[max(-9, -len(xy))])):
            if not free(tuple(end)) or ln.length < 3:
                continue
            d = end - back
            if np.linalg.norm(d) == 0:
                continue
            d = d / np.linalg.norm(d)
            p = Point(end)
            best = None
            for j in tree.query(p.buffer(gap_px)):
                if j == i:
                    continue
                q = np.asarray(nearest_points(p, lines[j])[1].coords[0])
                v = q - end
                dist = np.linalg.norm(v)
                if dist == 0 or dist > gap_px:
                    continue
                angle = np.degrees(np.arccos(np.clip(v @ d / dist, -1, 1)))
                if angle > max_angle:
                    continue
                if _through_buildings(end, q, mask):
                    continue
                if best is None or dist < best[0]:
                    best = (dist, q)
            if best is not None:
                bridges.append(LineString([end, best[1]]))
    return bridges


def smooth_line(ln, iterations=2):
    """Chaikin corner cutting: rounder curves, end points kept (so junctions stay joined)."""
    xy = np.asarray(ln.coords)
    for _ in range(iterations):
        if len(xy) < 3:
            break
        q = 0.75 * xy[:-1] + 0.25 * xy[1:]
        r = 0.25 * xy[:-1] + 0.75 * xy[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2], mid[1::2] = q, r
        xy = np.vstack([xy[0], mid[1:-1], xy[-1]])
    return LineString(xy)


def road_lines(mask, m_per_px):
    """Road centre lines (pixel coords) with width_m, plus which ones are gap bridges."""
    px = 1 / m_per_px
    road = ndimage.binary_closing(mask == ROAD, structure=disk(config.ROAD_SMOOTH_PX))
    holes, _ = ndimage.label(ndimage.binary_fill_holes(road) & ~road)
    small = np.bincount(holes.ravel()) < config.ROAD_HOLE_M2 * px * px
    small[0] = False
    road |= small[holes]
    # thin holes = the strip between two carriageways (any length, at most ROAD_MEDIAN_M wide)
    holes, n = ndimage.label(ndimage.binary_fill_holes(road) & ~road)
    if n:
        half_w = ndimage.maximum(ndimage.distance_transform_edt(holes > 0), holes, np.arange(1, n + 1))
        bld = ndimage.mean(mask == BUILDING, holes, np.arange(1, n + 1))
        thin = np.concatenate([[False], (np.asarray(half_w) <= config.ROAD_MEDIAN_M * px / 2)
                               & (np.asarray(bld) < 0.1)])
        road |= thin[holes]
    dist = ndimage.distance_transform_edt(road)

    paths = trace_skeleton(skeletonize(road))
    lines = [LineString([(c + 0.5, r + 0.5) for r, c in p]) for p in paths]
    merged = linemerge(lines) if lines else None
    lines = list(getattr(merged, "geoms", [merged])) if merged is not None and not merged.is_empty else []
    lines = prune_spurs(lines, dist, config.ROAD_SPUR_M * px)
    bridges = bridge_long_gaps(lines, mask, config.ROAD_LONG_GAP_M * px, config.ROAD_LONG_GAP_ANGLE)
    bridges += bridge_gaps(lines + bridges, mask, config.ROAD_GAP_M * px, config.ROAD_GAP_ANGLE)

    free = _free_ends(lines + bridges)
    out = []
    for ln in lines:
        loose = free(ln.coords[0]) and free(ln.coords[-1]) and not any(ln.distance(b) < 1 for b in bridges)
        if loose and ln.length < config.ROAD_MIN_M * px:
            continue
        w = _width_px(ln, dist)
        tol = max(config.VEC_SIMPLIFY_M["Road"] * px, config.ROAD_SMOOTH_FRACTION * w)
        out.append((smooth_line(ln.simplify(tol)), w * m_per_px, False))
    for b in bridges:
        w = np.median([w for ln, w, _ in out if ln.distance(b) < 2] or [0])
        out.append((b, float(w), True))
    return out


# ---- Geo + GeoJSON -------------------------------------------------------------
def to_lonlat(geom, info):
    n = 256 * 2 ** info["zoom"]

    def fn(xy):
        X, Y = info["x0"] + xy[:, 0], info["y0"] + xy[:, 1]
        lon = X / n * 360 - 180
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * Y / n))))
        return np.column_stack([lon, lat])
    return shapely.transform(geom, fn)


def to_pixels(geom, info):
    """Inverse of to_lonlat (used to check the round trip)."""
    n = 256 * 2 ** info["zoom"]

    def fn(ll):
        lon, lat = ll[:, 0], np.radians(ll[:, 1])
        X = (lon + 180) / 360 * n
        Y = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n
        return np.column_stack([X - info["x0"], Y - info["y0"]])
    return shapely.transform(geom, fn)


def vectorize(mask, info):
    """Mask -> list of (pixel geometry, properties)."""
    mpp = info["m_per_px"]
    feats = []
    for name in AREA_CLASSES:
        polys = (building_polygons(mask, mpp) if name == "Building" else
                 mask_to_polygons(mask == CLASS_NAMES.index(name), config.VEC_SIMPLIFY_M[name] / mpp))
        for poly in polys:
            feats.append((poly, {"class": name, "area_m2": round(poly.area * mpp * mpp, 1)}))
    for line, width_m, bridge in road_lines(mask, mpp):
        feats.append((line, {"class": "Road", "length_m": round(line.length * mpp, 1),
                             "width_m": round(width_m, 1), "gap_bridge": bridge}))
    return feats


def write_geojson(feats, info, path):
    out = {"type": "FeatureCollection", "features": []}
    for i, (geom, props) in enumerate(feats):
        g = shapely.set_precision(to_lonlat(geom, info), 1e-7)    # ~1 cm
        out["features"].append({"type": "Feature", "id": i, "properties": props,
                                "geometry": json.loads(shapely.to_geojson(g))})
    path.write_text(json.dumps(out))
