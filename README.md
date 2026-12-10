# Satellite Site Map Generator

Pick a point on the map and get a clean, print-ready **site map** of that area: buildings coloured by use, roads by type with street names, and land cover (forest, grass, vacant plots, water). The map is exported as an A4 PDF, a PNG and GeoJSON.

The core is a semantic segmentation model (U-Net) trained for Islamabad. It labels every pixel of ~0.5 m satellite imagery. The pixel masks are then turned into vector shapes and combined with Google Open Buildings and OpenStreetMap to produce the final map.

```
lat, lon, size  ->  satellite image  ->  U-Net  ->  pixel mask  ->  polygons + road lines
                                                                        |
                                       Google buildings + OSM tags  ->  site map (PDF / PNG / GeoJSON)
```

---

## Contents

- [Features](#features)
- [How the system works](#how-the-system-works)
  - [1. User flow (web app)](#1-user-flow-web-app)
  - [2. Backend job flow](#2-backend-job-flow)
  - [3. The map pipeline step by step](#3-the-map-pipeline-step-by-step)
  - [4. Where each part of the map comes from](#4-where-each-part-of-the-map-comes-from)
- [The model](#the-model)
- [Results](#results)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running](#running)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Resource limits](#resource-limits)
- [Data sources and licensing](#data-sources-and-licensing)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
  - [Next: rural / desert houses and huts](#next-rural--desert-houses-and-huts)

---

## Features

- **Any location:** type coordinates or click on the map. Areas from 200 m to 2 km per side.
- **7 land-cover classes per pixel:** Other, Building, Road, Forest, Grass, Vacant, Water.
- **Accurate building outlines:** Google Open Buildings outlines, plus the model's buildings where Google has none (houses built after May 2023).
- **Road types and names:** main road, service road, street and footpath, matched to OpenStreetMap.
- **Building use:** Residential, Commercial, Religious, Educational, Institutional or Under construction, from OSM tags and a size rule.
- **Print-ready output:** A4 landscape map with legend, north arrow, scale bar, area-of-interest box and credits.
- **Web app:** React front end with live progress, a category breakdown, layer toggles and print/download.
- **Built for a shared GPU:** one job at a time, GPU memory capped at 5 GB, low CPU priority.

---

## How the system works

### 1. User flow (web app)

```
 ┌───────────────┐   ┌────────────┐   ┌──────────────────────┐   ┌────────────┐   ┌──────────────┐
 │ 1. Location   │ → │ 2. Area    │ → │ 3. Run + progress    │ → │ 4. Map     │ → │ 5. Sheet     │
 │ coords or     │   │ side length│   │ live stage + % bars  │   │ layers +   │   │ print A4 PDF │
 │ map click     │   │ 200–2000 m │   │                      │   │ categories │   │ GeoJSON      │
 └───────────────┘   └────────────┘   └──────────────────────┘   └────────────┘   └──────────────┘
```

1. **Location.** The user pastes coordinates (for example `33.68956, 72.81538`, as copied from Google Maps) or clicks on the map.
2. **Area.** The user sets the side length of the square site. The app then calls `/api/check`, which says whether the site is **new** (Google building data must be downloaded once) and whether a saved result already exists.
3. **Run.** The app creates a job and polls it every second. The progress panel shows the current stage, the number of downloaded image tiles and, for new sites, the Google download percentage.
4. **Map.** The result is drawn on a Leaflet map with toggles for satellite imagery, the model's category overlay and the vector layers. An optional **Categories** panel shows area and share per class, buildings by use and source, and road length by type.
5. **Sheet.** The user can view and print the A4 site map, or download the PDF, PNG and GeoJSON.

If a site was already made with the same coordinates and size, the saved result is returned at once.

### 2. Backend job flow

```
 React (web/)                        FastAPI (api/main.py)                    Pipeline (src/sitemap.py)
 ─────────────                       ─────────────────────                    ─────────────────────────
 POST /api/jobs  ───────────────►  saved result? ── yes ──► return it
                                         │ no
                                         ▼
                                   queue job (FIFO) ──► single worker thread ──► make_site_map(...)
 GET /api/jobs/{id} (every 1 s) ◄── status, stage,           ▲                         │
                                    tiles, google %          └──── progress(stage) ◄───┘
 GET /api/sites/{site}/{file}  ◄── PNG / PDF / GeoJSON written to outputs/web/{lat}_{lon}_{size}m/
```

- The model is **loaded once and warmed up** when the server starts, so a job only pays for prediction.
- Jobs run **one at a time** on one worker thread, because the GPU is shared. Other jobs wait in a queue, and the API reports each one's queue position.
- Errors are turned into plain messages, for example "Could not download the satellite image" or "The shared GPU is out of memory right now".
- Every job is logged to `outputs/logs/api.log` with per-stage timings.

### 3. The map pipeline step by step

`make_site_map(lat, lon, size_m)` in [src/sitemap.py](src/sitemap.py) is the single entry point. Both the web API and the command line use it. Slow downloads run **in parallel** with the image and model steps.

| # | Stage | What happens | Code |
|---|---|---|---|
| 0 | **Google buildings** (new sites only) | Streams Google's 1.3 GB regional file **once** and keeps every building in a 50 km box around the site, split into ~5 km grid files. Later sites in that region read only the grid files they touch, in under a second. Runs in the background. | [src/google_cache.py](src/google_cache.py) |
| 0 | **OSM data** (background) | Fetches OSM roads (with `highway`, `name`, `name:en`, `ref`) and OSM places (shops, mosques, schools, land use) for the site from Overpass. The results are cached per site. | [src/attributes.py](src/attributes.py), [src/labels.py](src/labels.py) |
| 1 | **Satellite image** | Asks Esri's tilemap for the highest zoom (18, down to 17) that fully covers the site, warns if it's below 18, and stops with "No satellite imagery for this place" if none does. Downloads the tiles 4 connections at a time, caches them in `data/cache/esri/` (grey "Map data not yet available" tiles are recognised and never cached), and stitches them into one image. | [src/imagery.py](src/imagery.py) |
| 2 | **Model** | Runs the U-Net (`models/r3_best.pt`) on the image. A 1 km site fits in one 2048 px window; larger sites use overlapping windows to avoid seams. The output is per-pixel class probabilities, then a class mask. | [src/predict.py](src/predict.py), [src/model.py](src/model.py) |
| 3 | **Clean mask** | Removes small specks (Building < 15 m², Road < 30 m², …) and refills them from neighbours. Fills holes inside buildings. Turns long thin "Other" strips between vacant plots into unpaved streets. | [src/postprocess.py](src/postprocess.py) |
| 4 | **Vectorize** | Area classes become simplified polygons. Building blobs are split at narrow necks and squared to right angles. Roads are skeletonized into centre lines: spurs are cut, gaps are bridged, lines are smoothed and each line gets a measured width. Pixels are converted to lat/lon. | [src/vectorize.py](src/vectorize.py) |
| 5 | **Attributes** | **Road type and name:** each line is matched to the OSM road it runs along; without a match, the type comes from the measured width. Short dead-end spurs with no OSM match are dropped where OSM is mapped. **Buildings:** Google outlines replace ours; ours are kept only where Google covers < 30% of them. **Use:** from OSM outlines, points and land use, then a rule (≥ 600 m² next to a main road = Commercial), otherwise Residential. | [src/attributes.py](src/attributes.py) |
| 6 | **Render** | Draws the A4 landscape map: faint land cover, vacant plots, buildings filled by use, main roads as double red lines, service roads orange, streets navy, dashed footpaths, street-name labels, AOI box, "My Site" star, north arrow, scale bar, legends and credits. | [src/render.py](src/render.py) |
| 7 | **Summary** | Writes `result.json` with bounds, per-class areas, building counts by use and source, road length by type, warnings and stage timings. | [src/sitemap.py](src/sitemap.py) |

**Graceful degradation.** If Google data cannot be downloaded, the map is still made with the model's buildings and a "lower accuracy" warning. If OSM cannot be reached, road types fall back to measured width and building use to the size rule. All warnings are shown to the user.

**Outputs per site** (`outputs/web/{lat}_{lon}_{size}m/` or `outputs/{name}/`):

| File | Content |
|---|---|
| `site_map.pdf` / `site_map.png` | Final A4 site map (300 dpi PNG) |
| `site_map.geojson` | Map features with `layer`, `type`, `use` and `name` |
| `site.geojson` | Full vector output with all attributes (`road_type`, `type_from`, `osm_id`, `use_from`, `source`, …) |
| `site_image.png` | The satellite image used |
| `site_mask.png` / `site_categories.png` | Cleaned class mask, and a transparent colour overlay for the web map |
| `result.json` | Summary, bounds, warnings, timings, file list |

### 4. Where each part of the map comes from

| Map element | Source |
|---|---|
| Building outlines | Google Open Buildings v3 (confidence ≥ 0.70). The model's buildings are used only where Google has none. |
| Road geometry | Our model (centre lines + widths) |
| Road type | OSM `highway` tag of the matched road; otherwise the measured width |
| Street names | OSM `name:en`, then `name`, then `ref` |
| Building use | OSM tags (outlines, points, land use), then the size + main-road rule, otherwise Residential |
| Forest, grass, vacant, water | Our model |

---

## The model

- **Architecture:** U-Net with an ImageNet-pretrained ResNet34 encoder (`segmentation_models_pytorch`).
- **Loss:** Cross-Entropy + Dice (Dice helps with thin roads and small houses). **Metric:** per-class IoU.
- **Classes:** `0 Other · 1 Building · 2 Road · 3 Forest · 4 Grass · 5 Vacant · 6 Water`.

### Training strategy

There is no hand-labelled Islamabad data, so the model is trained in three rounds.

| Round | Data | Result |
|---|---|---|
| **1** | LoveDA urban (0.3 m, Chinese cities) | mIoU 0.515. Misses most Islamabad houses (domain shift). |
| **2** | LoveDA urban + rural, 7 classes | mIoU 0.493. Used to make pseudo-labels. |
| **3** | Fine-tuned from Round 2 on **Islamabad tiles** + 200 LoveDA images per epoch, strong colour augmentation | **G-11 validation mIoU 0.620** → `models/r3_best.pt` (production model) |

**How the Islamabad labels are built**

1. Esri imagery for 7 areas: F-7, F-8, G-9 edge, G-11, I-8, E-11 and FMC.
2. **Buildings** are rasterized from Google Open Buildings and **roads** from OSM (widths by road type).
3. All other pixels are **pseudo-labelled** by the Round 2 model, keeping only confident predictions (≥ 0.6, with test-time augmentation). A green-and-smooth texture rule adds lawns as Grass, which the Round 2 model cannot see.
4. Uncertain pixels and a 2 px ring around labels are set to **ignore**. A wrong label does more harm than no label.

**Data split:** training on F-7, F-8, G-9 edge, I-8 and E-11 (231 tiles of 512×512). Validation on **G-11** (16 tiles). **FMC (Faisal Margalla City)** is never used for training and serves as the test area.

---

## Results

Test area FMC, scored against Google buildings and OSM roads ([outputs/fmc_scores.csv](outputs/fmc_scores.csv)):

| Model | Building IoU | Road IoU | Building recall | Road recall |
|---|---|---|---|---|
| Round 2 (best, contrast stretch) | 0.422 | 0.272 | 0.67 | 0.32 |
| **Round 3 (plain image)** | **0.447** | **0.379** | **0.76** | **0.58** |

Round 3 improves road IoU by 39% and building IoU by 6%, and no longer needs contrast stretching. The scores are conservative: real houses that are missing from Google's 2023 data count as false positives.

Pipeline on the final map: **97%** of FMC road length is typed from OSM.

**Typical run time** for a 1 km site on the DGX Spark: about 20 s when everything is cached. A site in a new area takes 2–4 min, mostly for the image download. The one-time Google download for a new region adds a few minutes.

---

## Project structure

```
house_segmentation/
├── config.py                 All settings: areas, paths, thresholds, map styles, web limits, resource caps
├── requirements.txt
├── TASKS.md                  Detailed checklist, decisions and experiment log
│
├── api/
│   └── main.py               FastAPI backend: job queue, progress, file serving, serves web/dist
│
├── web/                      React + Vite + Leaflet front end
│   └── src/
│       ├── App.jsx           Location → area → run → map → sheet flow
│       ├── api.js            Client for the backend
│       └── components/       MapView, Progress, Categories, Sheet
│
├── src/
│   ├── sitemap.py            make_site_map(): the end-to-end pipeline
│   ├── imagery.py            Esri tile download, cache, tile ↔ lat/lon math
│   ├── google_cache.py       Google Open Buildings, downloaded once per region, grid-split cache
│   ├── labels.py             Google streaming, Overpass/OSM helpers, training base masks
│   ├── model.py              U-Net build/load, CE + Dice loss
│   ├── predict.py            Sliding-window prediction, scoring
│   ├── postprocess.py        Mask cleaning (specks, holes, unpaved streets)
│   ├── vectorize.py          Masks → polygons, square buildings, road centre lines → GeoJSON
│   ├── attributes.py         Road types/names, spur filter, Google buildings merge, building use
│   ├── render.py             A4 site map rendering + map GeoJSON
│   ├── pseudo.py             Pseudo-labels (confidence + TTA + green/grass rule)
│   ├── datasets.py           Islamabad tiles, LoveDA (read straight from zip), augmentations
│   ├── train.py              Training loop, IoU, early stopping, checkpoints, resume
│   ├── resources.py          CPU/GPU limits
│   ├── classes.py            Class names, colours, LoveDA mapping
│   └── viz.py                Check pictures, error maps, learning curves
│
└── scripts/
    ├── make_site_map.py      One command: lat/lon → site map
    ├── make_islamabad_data.py  Training data: images + base masks
    ├── make_pseudo_labels.py   Fill unknown pixels
    ├── make_tiles.py           512×512 tiles (train / val)
    ├── eval_fmc.py             Building/Road IoU on FMC
    ├── predict_area.py         Predict + clean one training area
    ├── make_vectors.py         Mask → GeoJSON for one area
    ├── render_map.py           Map for one area
    └── test_fmc.py             Reproduce reference FMC numbers
```

`data/`, `models/`, `outputs/`, `.venv/` and `web/node_modules/` are not in git.

---

## Setup

Requirements: Python 3.11+, Node.js 18+, and an NVIDIA GPU (developed on a DGX Spark GB10 with CUDA 13; the model also runs on CPU, more slowly).

```bash
# Python
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # DGX Spark / CUDA 13
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install fastapi uvicorn s2sphere opencv-python-headless

# Front end
cd web && npm install && npm run build && cd ..
```

**Model weights:** place `r3_best.pt` in `models/`. Weights are not stored in git.

**LoveDA** (only needed for training): download `Train.zip` and `Val.zip` from [Zenodo](https://zenodo.org/records/5706578) into `data/loveda/`. They are read straight from the zip files.

---

## Running

### Web app (production)

```bash
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open `http://<host>:8000`. The backend serves the built React app from `web/dist`.

### Web app (development, hot reload)

```bash
.venv/bin/uvicorn api.main:app --port 8010 --reload    # backend
cd web && npm run dev                                  # front end on :5173, proxies /api to :8010
```

### Command line

```bash
.venv/bin/python scripts/make_site_map.py --lat 33.68956 --lon 72.81538 --name FMC
.venv/bin/python scripts/make_site_map.py --lat 33.70 --lon 73.01 --size 800 --place "My site"
```

### Training pipeline (rebuild the model)

```bash
.venv/bin/python scripts/make_islamabad_data.py                         # 1. images + base masks
.venv/bin/python scripts/make_pseudo_labels.py                          # 2. pseudo-labels (needs models/r2_best.pt)
.venv/bin/python scripts/make_tiles.py                                  # 3. 512×512 tiles
.venv/bin/python src/train.py --tag r3 --loveda 200 --aug strong        # 4. fine-tune (run inside tmux)
.venv/bin/python scripts/eval_fmc.py --model models/r3_best.pt --tag r3 # 5. score on FMC
```

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Model, device, size limits, stage names, queue length, map styles |
| `GET` | `/api/check?lat=&lon=&size_m=` | `new_site` (Google download needed) and `saved` (result exists) |
| `POST` | `/api/jobs` | Body `{lat, lon, size_m, place?, reuse?}`. Creates a job or returns a saved result. |
| `GET` | `/api/jobs/{id}` | `status` (queued / running / done / error), `stage`, `done`, `image_tiles`, `google_pct`, `queue_position`, `elapsed`, `result` |
| `GET` | `/api/sites/{site}/{file}` | `site_map.png`, `site_map.pdf`, `site_map.geojson`, `site.geojson`, `site_image.png`, `site_categories.png` |

Job stages, in order: `google` (new sites only) → `image` → `model` → `vectors` → `map`.

---

## Configuration

Every setting lives in [config.py](config.py), grouped by section:

| Section | Examples |
|---|---|
| Areas and imagery | `AREAS`, `ZOOM`, `ESRI_WORKERS`, `MIN_ZOOM`, `NODATA_TILE_SHARE` |
| Google buildings | `GOOGLE_MIN_CONF`, `GOOGLE_REGION_KM`, `GOOGLE_GRID_DEG`, `BUILDINGS_FROM_GOOGLE` |
| Prediction and cleaning | `MAP_MODEL`, `MAP_PREDICT_TILE`, `CLEAN_MIN_BLOB_M2`, `STRIP_*` |
| Vectors | `VEC_SIMPLIFY_M`, `ROAD_*`, `BUILDING_*` |
| Attributes | `OSM_ROAD_TYPE`, `OSM_USE`, `USE_RULE_*` |
| Map style | `MAP_USE_COLORS`, `MAP_ROADS`, `MAP_AOI_M`, `MAP_DPI` |
| Web app | `WEB_MIN_SIZE_M`, `WEB_MAX_SIZE_M`, `WEB_DEFAULT_SIZE_M` |
| Resources | `GPU_MEM_LIMIT_GB`, `NICE_LEVEL`, `MAX_THREADS`, `BATCH_SIZE` |

---

## Resource limits

The system runs on a **shared** DGX Spark, so it limits itself (applied by [src/resources.py](src/resources.py)):

- GPU memory hard cap: **5 GB**. Jobs don't start if the machine has less than 8 GB free.
- CPU runs at `nice 10` with at most 4 threads.
- Mixed precision (bf16), batch size 4, 2 data-loader workers.
- One map job at a time. The Google file is streamed and filtered on the fly, not stored whole (~100 MB RAM).

Peak GPU use is about 2.1 GB during training and less during prediction.

---

## Data sources and licensing

| Source | Use | License |
|---|---|---|
| Esri World Imagery | Satellite image | Esri Master License Agreement. **See note below.** |
| Google Open Buildings v3 | Building outlines, training labels | CC BY 4.0 |
| OpenStreetMap | Roads, names, building use | ODbL, "© OpenStreetMap contributors" |
| LoveDA | Pre-training | See the dataset's terms on Zenodo |
| Open Cities AI Challenge *(planned, Phase 11)* | African building labels (drone images) | CC BY 4.0 or ODbL (to confirm) |
| RAMP *(planned, non-commercial only)* | Rural building labels | CC BY-NC 4.0 |
| OpenEarthMap *(planned, non-commercial only)* | Land cover incl. bareland / rangeland | Mostly CC BY-NC-SA 4.0, varies by region |

> **Imagery license note.** The current direct tile download of Esri World Imagery is **not covered** for offline export or ML extraction under Esri's terms. Non-commercial use needs an ArcGIS organizational account and the "World Imagery (for Export)" layer. Commercial use needs licensed imagery (for example Maxar, Airbus Pléiades or Planet SkySat) or your own drone imagery. A decision is pending; see `TASKS.md`, Phase 1.

---

## Known limitations

- **Attached houses** merge into one building in the model output. This is mostly hidden on the map because Google outlines are used where available.
- On **dual carriageways**, the model often finds only one carriageway.
- **Building use in new sectors** (such as FMC) relies mostly on the size rule, because OSM has few tags there.
- Only about **14% of FMC road length is named** in OSM.
- Map **colours are placeholders** until they are matched to the reference map.
- Accuracy is measured only for Building and Road. Other classes need hand-labelled test tiles.
- The model is tuned for **Islamabad**. Other cities may need fine-tuning.
- **Rural / desert areas don't work yet.** In Tharparkar (24.389797, 70.759353) the model finds no buildings: huts, hut compounds and small cement houses all come out as Vacant. See the plan below.
- Where Esri only has **zoom 17** imagery (~1 m/px), the map is made with a "lower detail" warning; the model was trained at ~0.5 m/px, so small houses and huts may be missed.

---

## Roadmap

- [ ] Test on a sector never used in training (G-10 / F-10) and compare FMC with the reference map
- [ ] Hand-labelled test tiles for all classes
- [ ] Round 4: better road labels, instance separation for attached houses, more data (OpenEarthMap)
- [ ] Resolve the imagery license (see above)
- [ ] ONNX export, if profiling shows the model step is a bottleneck

### Next: rural / desert houses and huts

**Goal:** find small houses in deserts and rural land, houses in shadow (under trees or next to taller buildings), and **huts**, for example the round thatch huts of Tharparkar.

**Test location:** 24.389797, 70.759353 (Tharparkar, Sindh).

**What the current model (r3) does there:**
- At zoom 18 (0.54 m/px) it marks 87% of the area Vacant and **0% Building**. It misses every hut, fence ring and small house.
- Zoom 19 is **not available** there. Esri sends grey placeholder tiles, and the model calls 84% of them Building. So 0.54 m/px is the best detail we can get.
- A hut is a round dark (thatch) or grey disc about **4–6 m across, only 8–12 px**. Huts sit in groups inside round thorn-fence rings, often under or next to trees. **Trees and wells look almost the same** (dark round blobs). Small cement houses are bright squares, some in tree shade.

**Plan (Phase 11), one step at a time:**
- [x] **1. Missing-imagery check** (done 2026-12-10): Esri's tilemap picks the highest zoom (18, down to `MIN_ZOOM` 17) that covers the whole site; grey placeholder tiles are recognised by colour (~98% grey vs at most 0.4% in 1,292 real tiles) and never cached; no coverage -> "No satellite imagery for this place" (web app shows it), zoom 17 -> "lower detail" warning. Result now includes `zoom` and `m_per_px`.
- [ ] **2. Desert / rural data from Thar + Africa.** LoveDA has no desert or African data: it is all Chinese cities, and its "rural" part is green farm villages. Many African rural areas look like Thar (round thatch huts in fenced compounds, sand, scattered trees), and some have cleaner labels, so we add them:
  - **Open Cities AI Challenge:** hand-made building labels on drone images of about 10–12 African cities and regions. These are the cleanest open-license building labels. The images are shrunk to 0.54 m/px so huts look the size they do in Esri.
  - **3–4 Sahel / East Africa hut-village boxes** (e.g. northern Nigeria, Niger, Sudan, Chad, Kenya, Ethiopia) with Esri + Google Open Buildings. This uses our existing pipeline, no new code.
  - **Thar boxes** around Tharparkar villages (Mithi, Islamkot, Chachro, Nagarparkar side), fewer than first planned because Africa adds volume. The test location above stays the **test** area; one Thar box is held out for **val**.
  - **RAMP + OpenEarthMap only if the project is non-commercial** (their licenses are NC). RAMP has rural building labels; OpenEarthMap has bareland / rangeland classes.
  - For Google labels: first check how many huts Google has (the confidence cut may need to go below 0.70), add OSM tracks, and use pseudo-labels with stricter rules, because trees and huts get confused.
  - Drone images and other satellites look different from Esri (colour, sharpness). Shrinking them plus our colour augmentation covers most of this. The Thar test score shows whether the African data helps.
- [ ] **3. Hand-label about 20 tiles** at the test location (huts, houses, trees, wells). Google will miss some huts, so this is the only honest score for small and shaded buildings.
- [ ] **4. Small and shaded objects:**
  - Train and predict on the image enlarged 2× (a hut becomes about 20 px).
  - Add a shadow / darkening augmentation.
  - Give small buildings more weight in the loss.
  - Lower the building cleanup minimum (now 15 m²; a hut is 12–28 m²).
- [ ] **5. Round 4 training:** Islamabad + Thar + LoveDA rural, within the 5 GB GPU cap. Score on the hand-labelled Thar tiles and check that FMC / G-11 don't get worse.
- [ ] **6. Map changes:**
  - Huts stay in the **Building** class. After the model runs, a round building under about 40 m² becomes a **"Hut"** (by shape). This needs less training data than a separate model class.
  - Huts are drawn as circles, not squared.
  - Add hut and compound counts to the categories.

Open questions:
- Keep huts as Building and split them out by shape (proposed), or make Hut its own model class?
- Commercial or non-commercial? Commercial means open-license labels only (Open Cities, Google, OSM). Non-commercial also allows RAMP and OpenEarthMap. This goes with the imagery license decision (see Data sources and licensing).

**Sources for this plan:**
- Open Cities AI Challenge: [Source Cooperative](https://source.coop/open-cities/ai-challenge), [README](https://data.source.coop/open-cities/ai-challenge/README.md), [Azavea overview of open building datasets](https://azavea.com/?p=14630). License is CC BY 4.0 or ODbL (sources disagree; check the dataset page before use)
- RAMP (DevGlobal + WHO, CC BY-NC 4.0): [Source Cooperative](https://source.coop/ramp/ramp), [Sentinel Hub review of open African building datasets](https://medium.com/sentinel-hub/challenges-of-large-open-source-datasets-for-building-detection-in-africa-4d1376f85894)
- Google Open Buildings (CC BY 4.0): [dataset site](https://sites.research.google/open-buildings/), [Mapping Africa's buildings (Google Research)](https://research.google/blog/mapping-africas-buildings-with-satellite-imagery/)
- OpenEarthMap (mostly CC BY-NC-SA 4.0, varies by region): [paper](https://arxiv.org/abs/2210.10732), [Zenodo](https://zenodo.org/record/7223446)

See [TASKS.md](TASKS.md) for the full checklist and experiment log.
