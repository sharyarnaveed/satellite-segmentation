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
REQUEST_DELAY_S = 0.1     # pause between tile downloads (be polite)

# ---- Labels ------------------------------------------------------------
GOOGLE_BUILDINGS_URL = ("https://storage.googleapis.com/open-buildings-data/v3/"
                        "polygons_s2_level_4_gzip/{token}_buildings.csv.gz")
GOOGLE_S2_TOKEN = "38d"   # S2 level-4 cell covering all our areas (from the Kaggle run)
GOOGLE_MIN_CONF = 0.70    # buildings below this confidence are not drawn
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
