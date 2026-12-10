"""One place for paths, areas and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---- Paths -------------------------------------------------------------
DATA = ROOT / "data"
ISB = DATA / "islamabad"
ISB_IMAGES = ISB / "images"          # {area}.png + {area}.json (georef info)
ISB_MASKS = ISB / "masks"            # {area}_base.png
ISB_FOOTPRINTS = ISB / "footprints"  # google_buildings.csv, osm_roads.json
ISB_PREVIEWS = ISB / "previews"      # overlays for checking by eye
ISB_TILES = ISB / "tiles"            # {train,val}/{images,masks}/{area}_{y}_{x}.png
LOVEDA = DATA / "loveda"             # Train.zip (read straight from the zip, not extracted)
TILE_CACHE = DATA / "cache" / "esri" # downloaded Esri tiles, reused on re-runs
MODELS = ROOT / "models"

# ---- Classes (defined in src/classes.py) ------------------------------
from src.classes import CLASS_NAMES, IGNORE, UNKNOWN  # noqa: E402,F401

# ---- Islamabad areas (center lat, lon); each becomes a size_m x size_m image
AREAS = {
    "F-7":      (33.7215, 73.0560),
    "F-8":      (33.7105, 73.0390),
    "G-9_edge": (33.6950, 73.0300),
    "G-11":     (33.6720, 72.9950),
    "I-8":      (33.6700, 73.0750),
    "E-11":     (33.6960, 72.9800),
    "FMC":      (33.68956, 72.81538),   # final test area, never trained on
}
TEST_AREAS = ["FMC"]      # kept out of pseudo-labeling and training
VAL_AREAS = ["G-11"]      # held out from training, used for validation / early stopping
AREA_SIZE_M = 1000
ZOOM = 18                 # Esri zoom 18 = ~0.5 m/px in Islamabad

# ---- Imagery -----------------------------------------------------------
ESRI_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
USER_AGENT = "house-seg-learning-project"
REQUEST_DELAY_S = 0.1     # pause between tile downloads (be polite), per connection
ESRI_WORKERS = 4          # tiles downloaded at the same time (4 connections; 1 = one by one)
# Missing imagery: where Esri has no tiles at a zoom (e.g. zoom 19 in Tharparkar) it sends grey
# "Map data not yet available" tiles. We ask Esri's tilemap which zoom is fully covered, and also
# spot those grey tiles by their colour (placeholder ~98% grey 204, real tiles at most 0.4%).
ESRI_TILEMAP_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/"
                    "tilemap/{z}/{y}/{x}/{h}/{w}")
MIN_ZOOM = 17             # lowest zoom we fall back to (~1 m/px); below that houses can't be seen
NODATA_GREY = 204         # placeholder tile colour
NODATA_TILE_SHARE = 0.8   # tile with more than this share of grey-204 pixels = "no data"

# ---- Labels ------------------------------------------------------------
GOOGLE_BUILDINGS_URL = ("https://storage.googleapis.com/open-buildings-data/v3/"
                        "polygons_s2_level_4_gzip/{token}_buildings.csv.gz")
GOOGLE_S2_TOKEN = "38d"   # S2 level-4 cell covering all our areas (from the Kaggle run)
GOOGLE_MIN_CONF = 0.70    # buildings below this confidence are not drawn
# New places (src/google_cache.py): the first site in a region streams Google's file once and keeps
# every building in a GOOGLE_REGION_KM box around it (Islamabad + Rawalpindi fit in 50 km),
# split into GOOGLE_GRID_DEG grid files so a later site reads only the few it touches.
GOOGLE_REGION_KM = 50
GOOGLE_GRID_DEG = 0.05    # ~5 km grid files
# Map building layer: Google outlines (fit houses better than ours, see Phase 6 alignment check) plus
# our model's buildings only where Google has none (houses built after Google's May 2023 imagery)
BUILDINGS_FROM_GOOGLE = True
GOOGLE_KEEP_OVERLAP = 0.3 # keep our building if Google covers less than this share of it
GOOGLE_KEEP_MIN_M2 = 20   # drop kept pieces smaller than this (after trimming off Google's outlines)
LABEL_MARGIN_M = 100      # fetch labels a bit beyond the image edge

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# Road width drawn into the mask, by OSM highway type (metres)
ROAD_WIDTH_M = {
    "motorway": 20, "trunk": 18, "primary": 14, "secondary": 11, "tertiary": 9,
    "motorway_link": 8, "trunk_link": 8, "primary_link": 8, "secondary_link": 7, "tertiary_link": 7,
    "residential": 6, "unclassified": 6, "service": 5, "living_street": 5,
    "track": 4, "footway": 2, "path": 2, "pedestrian": 3, "cycleway": 2, "steps": 2,
}
SKIP_ROADS = {"footway", "path", "steps", "cycleway", "pedestrian"}  # too thin / often hidden by trees

# ---- Pseudo-labels (fill UNKNOWN pixels with confident Round 2 predictions)
PSEUDO_MODEL = MODELS / "r2_best.pt"
PSEUDO_CONF = 0.6                     # keep a prediction only if the model is this sure
PSEUDO_CLASSES = ["Other", "Forest", "Vacant"]   # from the model; Building/Road/Water -> ignore
PSEUDO_MIN_BLOB_PX = 50               # smaller specks -> ignore (~12 m2 at 0.5 m/px)
PSEUDO_EDGE_PX = 2                    # ring around buildings/roads -> ignore
PSEUDO_TTA = True                     # average over flips/rotation for steadier answers
PSEUDO_STRETCH = True                 # predict on contrast-stretched image (better on FMC)

# Green rules (the Round 2 model cannot see lawns: it calls them "Other").
# Measured on F-7: lawn greenness ~0.17 / texture ~3, trees ~0.4 / ~12, roofs + bare ground ~0.03.
GREEN_EXG = 0.12                      # greenness (3*g - 1 on chromaticity, 7x7 mean) above this = green
GREEN_MIN_BRIGHT = 40                 # darker pixels (shadows): color is unreliable, rule not applied
GRASS_MAX_TEXTURE = 6.0               # green + smoother than this (7x7 std of brightness) = Grass
GRASS_MIN_BLOB_PX = 200               # Grass patches smaller than this -> ignore (~50 m2)

# ---- Tiles (Step 5) ------------------------------------------------------
TILE_SIZE = 512
TILE_STRIDE_TRAIN = 256   # train tiles overlap by half (more variety from 5 areas)
TILE_STRIDE_VAL = 512     # val tiles don't overlap (each pixel scored once)
TILE_MAX_IGNORE = 0.6     # skip tiles where more than this share is Ignore (measured: drops ~5%)

# ---- Training (Step 6) ---------------------------------------------------
EPOCHS = 20               # Round 2 peaked at epoch 17
LR = 1e-4                 # lower than Round 2 (3e-4): we fine-tune, not start over
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 4   # stop if val mIoU hasn't improved for this many epochs

# ---- Cleaning predicted masks (Phase 6, src/postprocess.py) -------------
MAP_MODEL = MODELS / "r3_best.pt"     # model used for maps (plain images, no stretch)
# Prediction for maps: one 2048 px window covers a whole 1 km site in a single pass. 2x faster than
# 1024 px windows with the same accuracy (FMC Building 0.448 / Road 0.381 vs 0.447 / 0.379; G-11 same).
# Bigger sites use overlapping 2048 px windows.
MAP_PREDICT_TILE = 2048
MAP_PREDICT_OVERLAP = 128
CLEAN_MIN_BLOB_M2 = {"Building": 15, "Road": 30, "Forest": 30, "Grass": 30,
                     "Vacant": 50, "Water": 30}   # smaller patches are removed (1 px = ~0.25 m2)
CLEAN_BUILDING_HOLE_M2 = 25           # holes inside buildings smaller than this are filled
CLEAN_BUILDING_OPEN_PX = 0            # shave building edges by this radius (0 = off)
# Unpaved streets through empty plots: the model often calls them "Other" strips inside Vacant.
# Long thin Other strips with mostly Vacant on both sides -> Road (FMC: Road IoU 0.378 -> 0.381)
STRIP_MAX_WIDTH_M = 12                # wider Other areas are not streets
STRIP_MIN_LENGTH_M = 40
STRIP_MIN_WIDTH_M = 3                 # thinner = cracks / edges
STRIP_MIN_VACANT = 0.6                # share of Vacant along the strip's sides

# ---- Vectors (Phase 6, src/vectorize.py) --------------------------------
VEC_SIMPLIFY_M = {"Building": 0.5, "Forest": 1.5, "Grass": 1.5, "Vacant": 1.5,
                  "Water": 1.0, "Road": 1.0}   # max shift allowed when simplifying outlines
ROAD_SMOOTH_PX = 2        # close small notches in the road mask before thinning
ROAD_HOLE_M2 = 30         # fill holes in roads smaller than this (cars, trees over the road)
ROAD_SPUR_M = 8           # dead-end branches shorter than this (or than the road width) are cut
ROAD_GAP_M = 20           # bridge gaps up to this long between a road end and another road
ROAD_GAP_ANGLE = 40       # ... only if the bridge goes roughly straight on (degrees)
ROAD_MIN_M = 15           # loose road pieces (both ends free) shorter than this are dropped
ROAD_MEDIAN_M = 12        # fill thin gaps inside roads up to this wide (tree strip between carriageways)
ROAD_LONG_GAP_M = 60      # also join two road ends facing each other up to this far apart ...
ROAD_LONG_GAP_ANGLE = 15  # ... if both point at each other within this angle (straight streets)
ROAD_SMOOTH_FRACTION = 0.3  # simplify road lines by this share of their width (wide roads wobble less)

# Buildings
BUILDING_SPLIT_NECK_M = 1.5   # split blobs at necks this much narrower than both sides (0 = off)
BUILDING_SQUARE = True        # square building outlines (rotate to main direction, right angles)
BUILDING_STEP_M = 1.5         # steps / notches smaller than this are smoothed away when squaring
BUILDING_RECT_FILL = 0.85     # use the plain rotated rectangle if it covers the shape this well

# ---- Road types (Phase 7, src/attributes.py) ----------------------------
# Our road lines are matched to OSM roads; the OSM highway tag gives the map type.
OSM_ROAD_TYPE = {
    **dict.fromkeys(["motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link",
                     "trunk_link", "primary_link", "secondary_link", "tertiary_link"], "main"),
    "service": "service",
    **dict.fromkeys(["residential", "unclassified", "living_street", "road", "track"], "street"),
    **dict.fromkeys(["footway", "path", "pedestrian", "steps", "cycleway"], "footpath"),
}
ROAD_TYPES = ["main", "service", "street", "footpath"]   # most to least important
ROAD_MATCH_M = 10         # our line point counts as on an OSM road if within this (or width/2 + 4 m)
ROAD_MATCH_ANGLE = 30     # ... and running the same direction within this (degrees)
ROAD_MATCH_SHARE = 0.5    # line takes the OSM road that covers at least this share of it
# No OSM match: type from measured width. FMC widths: OSM residential median 6 m / p90 11 m,
# tertiary (the main roads) median 24 m / p10 9 m. Service roads can't be told apart by width.
ROAD_MAIN_MIN_M = 14      # this wide or wider = main
ROAD_MAIN_MIN_LEN_M = 50  # ... and at least this long and 3x longer than wide (shorter wide pieces are
                          # side-street stubs measured at a junction, FMC: 11 of them, all < 55 m)
ROAD_FOOTPATH_MAX_M = 3   # narrower = footpath
# Leafy sectors (F-7): bulges in the road edge (tree gaps, driveways) leave short dead-end branches.
# From the mask alone they look like broken pieces of tree-covered streets (every geometric rule tried
# cut as much real road as junk), so OSM decides: where OSM has roads nearby, a short dead end that
# matches no OSM road is dropped. Areas without OSM roads keep everything.
ROAD_UNMAPPED_SPUR_M = 30 # dead ends shorter than this, with no OSM match, are dropped ...
ROAD_OSM_NEARBY_M = 50    # ... if an OSM road is within this (the area is mapped)
ROAD_SPUR_TIP_M = 8       # ... and its free end is farther than this from any OSM road (cross-street stubs end on one)
ROAD_EDGE_M = 3           # ... and the free end is not within this of the image edge (road goes on outside)

# ---- Building use (Phase 7, src/attributes.py) ---------------------------
# From OSM tags; "*" = any value. When one building gets several uses, the most common
# non-Residential one wins, ties broken by BUILDING_USES order.
BUILDING_USES = ["Religious", "Educational", "Institutional", "Commercial", "Under construction",
                 "Residential"]
OSM_USE = {
    "Religious": {"amenity": ["place_of_worship"], "landuse": ["religious"],
                  "building": ["mosque", "church", "temple", "shrine", "religious", "chapel", "cathedral"]},
    "Educational": {"amenity": ["school", "college", "university", "kindergarten", "madrasa",
                                "language_school", "training", "music_school", "driving_school"],
                    "building": ["school", "college", "university", "kindergarten"], "landuse": ["education"]},
    "Institutional": {"amenity": ["hospital", "clinic", "doctors", "dentist", "police", "townhall",
                                  "courthouse", "post_office", "community_centre", "library", "fire_station",
                                  "embassy", "social_facility", "public_building"],
                      "healthcare": ["*"], "office": ["government", "diplomatic", "ngo", "association"],
                      "building": ["government", "public", "hospital", "civic", "military"],
                      "landuse": ["military", "institutional"]},
    "Commercial": {"shop": ["*"], "craft": ["*"], "office": ["*"],
                   "amenity": ["restaurant", "cafe", "fast_food", "bank", "fuel", "pharmacy", "marketplace",
                               "ice_cream", "bar", "food_court", "car_wash", "car_rental", "cinema",
                               "bureau_de_change", "money_transfer", "internet_cafe", "veterinary"],
                   "tourism": ["hotel", "guest_house", "hostel", "motel"],
                   "building": ["commercial", "retail", "office", "hotel", "supermarket", "kiosk", "shop",
                                "warehouse", "industrial"],
                   "landuse": ["commercial", "retail", "industrial"]},
    "Under construction": {"building": ["construction"], "landuse": ["construction"]},
    "Residential": {"building": ["house", "residential", "apartments", "detached", "terrace", "bungalow",
                                 "semidetached_house"], "landuse": ["residential"]},
}
USE_OVERLAP = 0.3         # OSM outline counts if it covers this share of our building (or vice versa)
USE_POINT_BUFFER_M = 4    # OSM points (shops, mosques...) count if within this of our building
USE_POINT_PER_M2 = 1000   # when points are the only evidence: need 1 point per this many m2 (F-7: merged
                          # blocks of ~20 houses, 2000-10000 m2, turned Commercial from a single shop point)
                          # (Google/OSM outlines sit ~4 m off the imagery, see Phase 6)
# Rule when OSM says nothing (new sectors like FMC have almost no OSM tags):
# big building right next to a main road = Commercial (plazas along the boulevards)
USE_RULE_COMMERCIAL_M2 = 600
USE_RULE_GROUP_GAP_M = 1  # buildings closer than this count as one group for the size (plaza = row of units)
USE_RULE_MAIN_ROAD_M = 25 # building edge within this of a main road centre line

# ---- Site map (Phase 6.3, src/render.py) -----------------------------------
# Built from the written description of the FMC reference map; colours are placeholders until we
# have the reference image to match.
MAP_PLACE_NAMES = {"FMC": "Faisal Margalla City, Islamabad", "F-7": "Sector F-7, Islamabad",
                   "F-8": "Sector F-8, Islamabad", "G-11": "Sector G-11, Islamabad",
                   "E-11": "Sector E-11, Islamabad", "I-8": "Sector I-8, Islamabad",
                   "G-9_edge": "Sector G-9, Islamabad"}
MAP_AOI_M = 400           # dashed orange area-of-interest box around the site (side length)
MAP_DPI = 300             # PNG resolution (A4 landscape)
MAP_BACKGROUND = "#f5f3ee"
MAP_LANDCOVER = {"Forest": "#c5ddb5", "Grass": "#dcedc8", "Water": "#a8d1ee"}   # drawn faintly
MAP_USE_COLORS = {"Residential": "#f6d7a7", "Commercial": "#7fa7d9", "Religious": "#8fd19e",
                  "Educational": "#c9a6e0", "Institutional": "#e7a98f", "Under construction": "#d0cdc7",
                  "Vacant plot": "#efe8d6"}
MAP_BUILDING_EDGE = "#6b5a48"
MAP_ROADS = {   # colour, line width (pt), dash; main roads are a double line (red edges, light centre)
    "main": {"color": "#d62828", "width": 4.2, "inner": 2.2, "label": "Main road"},
    "service": {"color": "#f08c00", "width": 2.2, "label": "Service road"},
    "street": {"color": "#1d2f6f", "width": 1.3, "label": "Street"},
    "footpath": {"color": "#8a8a8a", "width": 0.9, "dash": (3, 2), "label": "Footpath"},
}
MAP_LABEL_MIN_M = 40      # don't label road pieces shorter than this
MAP_LABEL_SPACING_M = 250 # repeat a street name at most this often

# ---- Web app (api/ + web/) -----------------------------------------------
WEB_OUTPUTS = ROOT / "outputs" / "web"   # one folder per site: {lat}_{lon}_{size}m
WEB_MIN_SIZE_M = 200      # site side length the user may pick
WEB_MAX_SIZE_M = 2000     # bigger = slower and more memory (2 km = ~4000 x 4000 px)
WEB_DEFAULT_SIZE_M = 1000

# ---- Resource limits (shared machine)----------------------------------
NICE_LEVEL = 10           # run at low CPU priority
MAX_THREADS = 4           # cap numpy / BLAS / torch CPU threads
CSV_LINE_BATCH = 50_000   # lines handled at once while streaming Google buildings

# GPU (GB10 shares ~130 GB of memory with the whole machine, so we take a small slice)
GPU_MEM_LIMIT_GB = 5      # hard cap for PyTorch on the GPU; going above raises OutOfMemory
GPU_MIN_FREE_GB = 8      # don't start if the machine has less free than this (cap + headroom)
BATCH_SIZE = 4            # 512x512 tiles per step (small = less memory)
NUM_WORKERS = 2           # data-loading processes
USE_BF16 = True           # mixed precision: about half the memory, faster on GB10
