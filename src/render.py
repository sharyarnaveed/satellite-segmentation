"""Phase 6.3: site map (A4 landscape PNG + PDF) and a map GeoJSON from the vectors.

Drawn in metres around the image centre (Web Mercator pixels x m_per_px: north up, true shape).
Map on the left; legend (Roads, Traced Buildings, Land cover), north arrow, scale bar, location and
coordinates on the right. Styles live in config.MAP_*.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrow, Patch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from shapely.ops import linemerge, unary_union  # noqa: E402

import config  # noqa: E402
from src.vectorize import to_pixels  # noqa: E402

A4 = (11.69, 8.27)   # inches, landscape


def load_features(geojson_path, info, W, H):
    """GeoJSON -> [(geometry in metres from the image centre, y up, properties)]."""
    mpp = info["m_per_px"]

    def to_m(g):
        g = to_pixels(g, info)
        return shapely.transform(g, lambda xy: np.column_stack([(xy[:, 0] - W / 2) * mpp,
                                                                (H / 2 - xy[:, 1]) * mpp]))
    feats = json.loads(open(geojson_path).read())["features"]
    return [(to_m(shapely.from_geojson(json.dumps(f["geometry"]))), f["properties"]) for f in feats]


def _poly_patch(poly, **kw):
    """Polygon with holes as one matplotlib patch."""
    verts, codes = [], []
    for ring in [poly.exterior, *poly.interiors]:
        xy = np.asarray(ring.coords)
        verts += xy.tolist()
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return PathPatch(MPath(verts, codes), **kw)


def _label_angle(line, d):
    a, b = line.interpolate(max(d - 5, 0)), line.interpolate(min(d + 5, line.length))
    ang = np.degrees(np.arctan2(b.y - a.y, b.x - a.x))
    return (ang + 90) % 180 - 90          # keep text upright


def _draw_labels(ax, roads, m_per_pt):
    """Street names along the roads, just beside the line (not on it), at the middle of each long
    enough piece, spaced out."""
    by_name, rtype = {}, {}
    for g, p in roads:
        name = p.get("name", "")
        if name and name.isascii():        # Urdu-only names need a shaping font: skipped
            by_name.setdefault(name, []).append(g)
            rtype.setdefault(name, p.get("road_type", "street"))
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for name, lines in by_name.items():
        u = unary_union(lines)
        merged = linemerge(u) if u.geom_type == "MultiLineString" else u
        pieces = sorted(getattr(merged, "geoms", [merged]), key=lambda g: -g.length)
        placed = []
        off = (config.MAP_ROADS[rtype[name]]["width"] / 2 + 4) * m_per_pt   # half road + half text + gap
        for ln in pieces:
            if ln.length < config.MAP_LABEL_MIN_M:
                break
            n = max(1, int(ln.length // config.MAP_LABEL_SPACING_M))
            for k in range(n):
                d = ln.length * (k + 0.5) / n
                pt = ln.interpolate(d)
                if any(pt.distance(q) < config.MAP_LABEL_SPACING_M for q in placed):
                    continue
                placed.append(pt)
                ang = _label_angle(ln, d)
                nx, ny = -np.sin(np.radians(ang)), np.cos(np.radians(ang))   # left of the upright text
                ax.text(pt.x + off * nx, pt.y + off * ny, name, fontsize=5.5, rotation=ang, rotation_mode="anchor",
                        ha="center", va="center", color="#222222", path_effects=halo, zorder=20)


def _north_arrow(ax, x, y, size):
    ax.add_patch(FancyArrow(x, y, 0, size, width=size * 0.18, head_width=size * 0.45,
                            head_length=size * 0.45, length_includes_head=True, color="#222222",
                            transform=ax.transAxes, clip_on=False))
    ax.text(x, y + size + 0.02, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13, fontweight="bold")


def _scale_bar(ax, length_m):
    x0, x1 = ax.get_xlim()
    y0, _ = ax.get_ylim()
    sx, sy = x0 + 0.04 * (x1 - x0), y0 + 0.035 * (x1 - x0)
    h = 0.008 * (x1 - x0)
    for k in range(4):
        ax.add_patch(Rectangle((sx + k * length_m / 4, sy), length_m / 4, h, zorder=30,
                               facecolor="#222222" if k % 2 == 0 else "white", edgecolor="#222222", lw=0.6))
    for k, lab in [(0, "0"), (2, f"{length_m // 2:.0f}"), (4, f"{length_m:.0f} m")]:
        ax.text(sx + k * length_m / 4, sy + h * 1.6, lab, ha="center", va="bottom", fontsize=6.5, zorder=30,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def render_site_map(feats, info, W, H, place, out_base, title="Site Map"):
    """Draw the map and save out_base.png + out_base.pdf. Returns the figure paths."""
    mpp = info["m_per_px"]
    lat, lon = info["center"]
    half_w, half_h = W / 2 * mpp, H / 2 * mpp
    fig = plt.figure(figsize=A4)
    ax = fig.add_axes([0.02, 0.04, 0.70, 0.92])
    ax.set_facecolor(config.MAP_BACKGROUND)
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-half_h, half_h)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.2)

    polys = [(g, p) for g, p in feats if g.geom_type in ("Polygon", "MultiPolygon")]
    roads = [(g, p) for g, p in feats if p["class"] == "Road"]
    # Land cover (faint), vacant plots, buildings by use
    for g, p in polys:
        if p["class"] in config.MAP_LANDCOVER:
            for q in getattr(g, "geoms", [g]):
                ax.add_patch(_poly_patch(q, facecolor=config.MAP_LANDCOVER[p["class"]], edgecolor="none", zorder=1))
        elif p["class"] == "Vacant":
            for q in getattr(g, "geoms", [g]):
                ax.add_patch(_poly_patch(q, facecolor=config.MAP_USE_COLORS["Vacant plot"], edgecolor="#b9ae95",
                                         lw=0.4, linestyle=(0, (2, 2)), zorder=2))
    # Roads: per type, least important first; main roads as a double line
    for rtype in reversed(list(config.MAP_ROADS)):
        st = config.MAP_ROADS[rtype]
        lines = [g for g, p in roads if p.get("road_type", "street") == rtype]
        for g in lines:
            xy = np.asarray(g.coords)
            ax.plot(xy[:, 0], xy[:, 1], color=st["color"], lw=st["width"], solid_capstyle="round",
                    solid_joinstyle="round", linestyle=(0, st["dash"]) if "dash" in st else "-",
                    zorder=5 + 2 * (3 - list(config.MAP_ROADS).index(rtype)))
        if "inner" in st:
            for g in lines:
                xy = np.asarray(g.coords)
                ax.plot(xy[:, 0], xy[:, 1], color="white", lw=st["inner"], solid_capstyle="round",
                        solid_joinstyle="round", zorder=12)
    for g, p in polys:
        if p["class"] == "Building":
            for q in getattr(g, "geoms", [g]):
                ax.add_patch(_poly_patch(q, facecolor=config.MAP_USE_COLORS.get(p.get("use", "Residential")),
                                         edgecolor=config.MAP_BUILDING_EDGE, lw=0.35, zorder=14,
                                         hatch="////" if p.get("use") == "Under construction" else None))
    ax_w_pt = ax.get_position().width * A4[0] * 72
    _draw_labels(ax, roads, 2 * half_w / ax_w_pt)

    # Area of interest + site
    a = config.MAP_AOI_M / 2
    ax.add_patch(Rectangle((-a, -a), 2 * a, 2 * a, fill=False, edgecolor="#f08c00", lw=1.6,
                           linestyle=(0, (5, 3)), zorder=25))
    ax.plot(0, 0, marker="*", markersize=17, color="#e00000", markeredgecolor="white", markeredgewidth=0.9,
            zorder=26)
    ax.text(0, -14, "My Site", ha="center", va="top", fontsize=8, fontweight="bold", color="#b00000", zorder=26,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    _scale_bar(ax, 200 if half_w > 300 else 100)

    # Side panel: title, north arrow, legend, location
    side = fig.add_axes([0.74, 0.04, 0.24, 0.92])
    side.axis("off")
    side.text(0.0, 1.0, title, fontsize=17, fontweight="bold", va="top")
    side.text(0.0, 0.955, place, fontsize=9, va="top", color="#444444")
    _north_arrow(side, 0.85, 0.86, 0.07)

    renderer = fig.canvas.get_renderer()
    top = [0.80]

    def add_legend(handles, labels, title, **kw):
        leg = side.legend(handles, labels, title=title, loc="upper left", bbox_to_anchor=(0.0, top[0]),
                          frameon=False, fontsize=8, title_fontsize=9, alignment="left", handlelength=3, **kw)
        side.add_artist(leg)
        bb = leg.get_window_extent(renderer).transformed(side.transAxes.inverted())
        top[0] = bb.y0 - 0.03

    present_roads = [t for t in config.MAP_ROADS if any(p.get("road_type") == t for _, p in roads)]
    road_handles = []
    for t in present_roads:
        st = config.MAP_ROADS[t]
        if "inner" in st:
            road_handles.append((Line2D([], [], color=st["color"], lw=st["width"]),
                                 Line2D([], [], color="white", lw=st["inner"])))
        else:
            road_handles.append(Line2D([], [], color=st["color"], lw=st["width"],
                                       linestyle=(0, st["dash"]) if "dash" in st else "-"))
    from matplotlib.legend_handler import HandlerTuple
    add_legend(road_handles, [config.MAP_ROADS[t]["label"] for t in present_roads], "Roads",
               handler_map={tuple: HandlerTuple(ndivide=None, pad=-3)})
    uses = [u for u in config.MAP_USE_COLORS
            if any(p.get("use") == u for _, p in polys)
            or (u == "Vacant plot" and any(p["class"] == "Vacant" for _, p in polys))]
    add_legend([Patch(facecolor=config.MAP_USE_COLORS[u], edgecolor=config.MAP_BUILDING_EDGE, lw=0.5,
                      hatch="////" if u == "Under construction" else None) for u in uses], uses, "Traced Buildings")
    lc = [c for c in config.MAP_LANDCOVER if any(p["class"] == c for _, p in polys)]
    other = [Line2D([], [], marker="*", color="#e00000", markersize=11, lw=0),
             Patch(facecolor="none", edgecolor="#f08c00", linestyle=(0, (5, 3)), lw=1.4)]
    other += [Patch(facecolor=config.MAP_LANDCOVER[c]) for c in lc]
    add_legend(other, ["My Site", "Area of interest"] + lc, "Other")

    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    side.text(1.0, 0.07, f"{place}\n{abs(lat):.5f}° {ns}, {abs(lon):.5f}° {ew}", ha="right", va="bottom",
              fontsize=8.5, fontweight="bold")
    credit = ("Buildings: Google Open Buildings (CC BY 4.0), newer ones: segmentation model\n"
              "Roads, land cover: segmentation model on Esri World Imagery\n"
              if any(p.get("source") == "google" for _, p in polys) else
              "Buildings, roads, land cover: segmentation model on Esri World Imagery\n")
    side.text(1.0, 0.0, credit + "Road types, names, building use: © OpenStreetMap contributors", ha="right", va="bottom",
              fontsize=5.5, color="#666666")

    paths = []
    for ext in ("png", "pdf"):
        path = out_base.with_suffix("." + ext)
        fig.savefig(path, dpi=config.MAP_DPI if ext == "png" else None, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def map_geojson(src_path, out_path):
    """GeoJSON for the map: every feature with `layer` (building / road / landcover / vacant),
    `type` (road type or land-cover class), `use` and `name`. Geometry unchanged (WGS84)."""
    feats = json.loads(open(src_path).read())["features"]
    out = []
    for f in feats:
        p = f["properties"]
        if p["class"] == "Building":
            props = {"layer": "building", "type": "building", "use": p.get("use", "Residential"),
                     "name": p.get("name", ""), "area_m2": p["area_m2"], "use_from": p.get("use_from", ""),
                     "source": p.get("source", "model")}
        elif p["class"] == "Road":
            props = {"layer": "road", "type": p.get("road_type", "street"), "use": "", "name": p.get("name", ""),
                     "width_m": p["width_m"], "length_m": p["length_m"], "osm_highway": p.get("osm_highway", "")}
        elif p["class"] == "Vacant":
            props = {"layer": "vacant", "type": "Vacant plot", "use": "", "name": "", "area_m2": p["area_m2"]}
        else:
            props = {"layer": "landcover", "type": p["class"], "use": "", "name": "", "area_m2": p["area_m2"]}
        out.append({"type": "Feature", "id": f.get("id"), "properties": props, "geometry": f["geometry"]})
    open(out_path, "w").write(json.dumps({"type": "FeatureCollection", "features": out}))
    return out_path
