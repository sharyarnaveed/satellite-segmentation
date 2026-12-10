# House & Land-Cover Detection Model: Task List

**Goal:** train a model that looks at a high-detail satellite image of Islamabad (F-7, Faisal Margalla City, etc.) and marks every pixel as **Building, Road, Forest, Grass, Vacant, Water, or Other** (7 classes). Then we turn those marks into clean polygons and lines and draw the QGIS-style site map + GeoJSON, like we already do.

**Big change from before:** the old notebook (EuroSAT V2) gives **one label per 640 m square**. That's way too coarse for houses. Now we want **one label per pixel** on ~0.5 m imagery. That kind of model is called **semantic segmentation** (U-Net style). Our hand-tuned color rules from V2–V4 get replaced by the trained model. The old vector + map code (Step 3 + Step 4) was lost with the old notebook, so it was rebuilt in Phase 6 + 7.

```
Satellite image -> [trained model] -> pixel masks -> polygons/lines -> OSM attributes -> site map + GeoJSON
                   (replaces our HSV rules)        (Phase 6, done)    (Phase 7, done)    (Phase 6.3, done)
```

---

## Final output (what we're aiming for)
One function: `make_site_map(lat, lon)` -> a QGIS-style map PNG/PDF + GeoJSON, like the FMC reference map:
- Buildings filled by **use**: Residential, Commercial, Religious, Educational, Institutional, Under construction, Vacant plot
- Roads by **type**: Main road (double red), Service road (orange), Street (navy), Footpath (dashed grey)
- Street name labels along the roads
- Dashed orange area-of-interest box, red star "My Site", north arrow, legend, location + coordinates text

**Where each part comes from:**
| Part | Source |
|---|---|
| Building shapes | Google Open Buildings outlines (fit houses better), + our trained model only where Google has none (newer houses), see Phase 6 |
| Road shapes | our trained model |
| Road type (main / service / street / footpath) | OSM `highway` tag of the matched OSM road (97% of FMC road length), else measured width from the mask |
| Building use (residential, commercial...) | **can't be seen reliably from above**, so: OSM tags (outlines, points, land use) + rule (big + next to main road = Commercial), default = Residential. Google Open Buildings has no use tags |
| Street names | OSM `name:en`, else `name`, else `ref` (the image has no text) |
| Under construction / vacant plot | could be an extra model class later (bare soil inside plot) |

---

## Phase 0: Setup
- [x] New Kaggle notebook `house_segmentation`. In the right panel: Accelerator -> **GPU T4 x2** (or P100), **Internet -> On** (needs a phone-verified account)
- [x] Install `segmentation-models-pytorch`, `torchgeo`, `rasterio`, `geopandas`, `shapely`, `albumentations`
- [x] Save files to `/kaggle/working/` (only this folder is kept, about 20 GB). Everything else is lost when the session ends
- [x] ~~Use **Save Version -> Save & Run All** for long training runs~~ not needed: training moved to the DGX (Phase 4B), long runs go in `tmux`
- [x] ~~Turn processed tiles and trained models into a **Kaggle Dataset**~~ not needed: everything is local now
- [x] Keep in mind: about 30 GPU hours a week and 12 hours max per session, so save checkpoints every few epochs
- [x] Decide final classes: `0 Other, 1 Building, 2 Road, 3 Forest, 4 Grass, 5 Vacant, 6 Water` (started with 5, added Vacant + Water in Round 2)

## Phase 1: Get training data
We need images **and** matching answer masks. Three sources, best used together:

- [x] **LoveDA dataset** (attached from Kaggle: mohammedjaveed/loveda-dataset, after the torchgeo download kept failing): 0.3 m images from Chinese cities and villages, labeled per pixel with building, road, water, barren, forest, agriculture, background. Close to our classes, so it's our main "study material"
- [x] **Map LoveDA classes to ours** (forest -> Forest, agriculture -> Grass, barren -> Vacant, water -> Water, background -> Other, no-data -> ignore 255)
- [x] **Islamabad imagery:** Esri zoom 18 (0.5 m/px), 1 km boxes for F-7, F-8, G-9 edge, G-11, I-8, E-11, FMC (separate CPU notebook `islamabad_dataset`)
- [x] **Islamabad building labels:** Microsoft footprints tried first, far too incomplete (F-7: 108, FMC: 91). Switched to **Google Open Buildings v3** (confidence >= 0.70): FMC 575 buildings, lines up well. Gaps: houses built after May 2023
- [x] **Islamabad road labels:** Overpass blocked on Kaggle (429 / empty replies), so used **Geofabrik Pakistan .osm.pbf**: 15,060 road pieces, widths drawn by road type
- [x] **Rasterize** buildings (1) + roads (2) into base masks, rest = 254 unknown, footpaths skipped (`islamabad/masks/{name}_base.png`)
- [x] **Pseudo-label** the unknown pixels with the Round 2 model (`scripts/make_pseudo_labels.py` -> `masks/{name}_pseudo.png`, previews in `previews/{name}_pseudo.jpg`). Rules: conf >= 0.6 + TTA (flips/rotation) on the stretched image; Google buildings / OSM roads never changed; model Building/Road/Water on unknown -> ignore (likely missed houses / shadows); 2 px ring around labels + specks < 50 px -> ignore. Round 2 can't see lawns (max Grass prob 0.2-0.4, calls them "Other"), so a **green rule** was added: Other/Vacant on green pixels -> ignore, green + smooth texture -> Grass (thresholds measured on F-7: lawn greenness ~0.17 / texture ~3, trees ~0.4 / ~12). Result: 60-70% of each image labeled, ignore 31-49%, cricket ground + lawns = Grass
- [x] ~~Save the dataset notebook and download its output~~ Kaggle output was lost, so the dataset was **rebuilt locally** with `scripts/make_islamabad_data.py` (all 7 masks match the Kaggle numbers exactly). Low-resource: Google file streamed + filtered on the fly (1.3 GB passes through, 14k buildings kept, ~100 MB RAM), roads from Overpass for just our 7 boxes (1,477 lines), Esri tiles cached in `data/cache/esri/`, Microsoft step dropped. Total on disk: ~71 MB
- [ ] Optional: add the real G-9 center and more sectors (G-10, F-10, I-10, DHA, Bahria)
- [ ] **Hand-label a small set (~20–40 tiles)** of F-7 / Faisal Margalla City in QGIS to fix what the footprints miss (trees, grass, small paths). This is our real "final exam" set
- [x] Check the imagery license (Esri World Imagery has use terms). If it's a problem, switch to a source that allows training
  - **Checked (2026-12-09), it is a problem as we use it now.** The World Imagery item says: licensed under the Esri Master License Agreement, the layer is *not for exporting tiles offline* (use "World Imagery (for Export)"). Esri's rules for AI extraction from World Imagery: needs an **ArcGIS organizational account**, the layer **can't be the direct input** (export a tile package first, max 150,000 tiles), results (vector + raster) are **non-commercial only**, derived rasters stay inside the organisation. We download tiles straight from the tile URL with no account, so this is not covered. Labels are fine: Google Open Buildings (CC BY 4.0) and OSM (ODbL, credit "© OpenStreetMap contributors").
  - **Decision needed:** (a) learning / non-commercial only -> get an ArcGIS org account, export tile packages from World Imagery (for Export), keep outputs non-commercial; (b) commercial / the web app -> buy imagery that allows ML + derived products (Maxar, Airbus Pléiades, Planet SkySat, ~0.3-0.5 m), or use own drone imagery. OpenAerialMap has **no** Islamabad coverage (checked). Sentinel-2 is free but 10 m, too coarse for houses

## Phase 2: Prepare the data
- [x] Cut big images into **512 × 512 tiles** (random crops of LoveDA, zoom 1x-2x) with matching mask tiles
- [x] Make sure image and mask line up exactly (overlay a few to check)
- [x] **Islamabad tiles** (`scripts/make_tiles.py`): 512 × 512 image + pseudo-mask tiles. Train = F-7, F-8, G-9_edge, I-8, E-11 (stride 256, **231 tiles**), val = **G-11** held out (no overlap, **16 tiles**), FMC not tiled (test, scored on the full image). Tiles > 60% Ignore skipped (12 in G-9_edge, 2 in E-11; Ignore is ~40% almost everywhere because of the label rings). Pixel shares (train): Other 12, Building 27, Road 12, Forest 7.5, Grass 2.0, Vacant 0.5, Water 0, Ignore 38. Overlay check (`previews/tiles_check.jpg`): labels line up. Seen there: shaded sports field in I-8 = Other (not Grass), bare plots in E-11 mostly Ignore/Other
- [ ] Split: hand-labeled Islamabad tiles (when we have them) go mostly in **test**, so we see real-world performance
- [x] Add augmentations: flips, rotations, brightness/contrast changes (helps the model handle different seasons and cameras)
- [x] Check class balance (roads are thin, so they're rare pixels; we may need a weighted loss)

## Phase 3: Build the model
- [x] **U-Net with a pretrained ResNet34 encoder** (from `segmentation_models_pytorch`). Pretrained means it already knows edges and shapes, so it learns faster with less data
- [x] Loss: **Cross-Entropy + Dice** (Dice helps with thin or small things like roads and small houses)
- [x] Metric: **IoU per class** (how much predicted area overlaps the real area)

## Phase 4: Train
- [x] Round 1: train on **LoveDA urban** only (U-Net + ResNet34, 30 epochs, ~72s/epoch). Best mIoU **0.515** (epoch 24), Building 0.63, Road 0.62 -> `best.pt`
- [x] Check it: learning curves + side-by-side predictions on val images
- [x] Test it straight on Islamabad tiles (FMC): misses most houses + streets, contrast stretch flips to 'everything is building' -> domain shift, needs Islamabad data
- [x] Round 2: **LoveDA urban + rural + Vacant & Water classes** (2522 train / 1669 val, 25 epochs, ~165s/epoch). Best mIoU **0.493 at epoch 17** (Water 0.62, Building 0.59, Road 0.55, Grass 0.50, Forest 0.38, Vacant 0.30) -> `r2_best.pt`. Overfits after epoch 17, so use ~17-20 epochs + early stopping next time
- [x] Test Round 2 on FMC: finds more roads than Round 1, some houses; with contrast stretch it finds many more houses and does NOT flip to "all buildings". Still misses many houses, and shadows -> Water. Round 3 needed
- [x] **FMC baseline (Round 2)** (`scripts/eval_fmc.py`, full 1 km FMC vs Google buildings + OSM roads, results in `outputs/fmc_scores.csv`): plain Building IoU **0.279** / Road **0.183**; stretch Building **0.422** / Road **0.272** (Building precision 0.54, recall 0.67; Road precision 0.62, recall 0.33). Unlabeled pixels count as "not building", so new houses Google missed lower precision (see `outputs/fmc_r2_stretch_errors.png`: many red "extras" in the north are real buildings). Most streets are missed. **Round 3 must beat these**
- [x] **Training code** (`src/train.py`, `src/datasets.py`): IslamabadTiles + LoveDAData (reads straight from `Train.zip`, no extract), bf16, AdamW + cosine, IoU per class (classes with no val labels left out of mIoU), val before training (epoch 0), early stopping (patience 4), `{tag}_last.pt` every epoch (+ `--resume`), `{tag}_best.pt`, `outputs/{tag}/history.csv` + `curves.png`
- [x] **Test run** (Islamabad only, from `r2_best.pt`, lr 1e-4, 3 epochs incl. a resume): **~26-30 s/epoch**, peak GPU **2.1 GB** (cap 5 GB). G-11 val mIoU 0.374 (epoch 0) -> **0.570** (epoch 3): Building 0.70 -> 0.79, Road 0.10 -> 0.52, Grass 0 -> 0.63, Forest 0.62 -> 0.85, but **Vacant 0.51 -> 0.23** (only 0.5% of Islamabad pixels, the model forgets it -> mix in LoveDA). Test checkpoints `models/r3_test_*.pt` can be deleted
- [x] Round 3: **fine-tune** `r2_best.pt` on Islamabad tiles + 200 random LoveDA images / epoch, `--aug strong` (stronger color jitter, gamma, test-time stretch on 30% of tiles), lr 1e-4, early stopping. Run in `tmux` from the user's terminal (jobs started from the Claude session got paused/killed from outside). **~48 s/epoch, peak GPU 2.1 GB**. Early stop at epoch 15, best G-11 mIoU **0.620 at epoch 11** (start 0.374): Building 0.81, Road 0.54, Forest 0.81, Grass 0.64, Vacant 0.53 -> `models/r3_best.pt`. Train + val loss still falling (no overfitting); Building/Road/Forest flat after epoch ~3 (limited by label quality); mIoU swings mostly from Vacant (0.6% of G-11 pixels, noisy)
- [x] **Round 3 on FMC** (`outputs/fmc_scores.csv`): **plain Building IoU 0.447 / Road 0.379** (R2 best: 0.422 / 0.272 with stretch) -> Road +39%, Building +6%, and no contrast stretch needed anymore. Building recall 0.30 -> 0.76. With stretch R3 gets worse on Buildings (0.332, precision 0.35: big false blobs on bare ground/scrub) but Road 0.406 -> **use R3 on plain images**. Remaining errors: main-road OSM labels offset from the real lanes, faint unpaved streets in empty plots missed, building edges too wide
- [ ] Ideas for Round 4: pick best epoch by val loss / smoothed mIoU (Vacant noise), better road labels (widths from the image, not fixed by OSM type), hand-labeled test tiles, ~~shift Google buildings onto the imagery~~ (dropped: the apparent ~4 m offset is our shadow-side blobs, see Phase 6 alignment check), shadows wrongly counted as building
- [x] Always save the best model of each round: `models/r2_best.pt`, `models/r3_best.pt` kept locally (Round 1 `best.pt` was lost on Kaggle)

## Phase 4B: Move from Kaggle to VS Code
Why: notebooks got messy (old cells, lost variables after restarts, files wiped). A proper project with Python files is easier to rerun, debug, and later turn into the web app.

**Bring these over from Kaggle first:**
- [x] Download `r2_best.pt` (now in `models/r2_best.pt`)
- [x] ~~Download `islamabad/` output~~ lost on Kaggle, rebuilt locally instead (see Phase 1)
- [x] Download both notebooks (`house-segmentation (2).ipynb`, `islamabad-dataset.ipynb`) as a reference for the code

**Decide where training runs (VS Code is just the editor):**
- [x] **Option A chosen:** DGX Spark (NVIDIA GB10, ~130 GB memory shared with the whole machine, CUDA 13, aarch64). PyTorch 2.14.1+cu130
- [x] ~~Option B: Kaggle/Colab~~ not needed
- [x] **Resource limits (shared machine)**, all in `config.py`, applied by `src/resources.py`: GPU memory cap **5 GB** (tested: blocks above), won't start with < 8 GB free, CPU `nice 10` + 4 threads, batch 4, 2 data workers, mixed precision. A 10 GB GPU test got killed by something outside our session, so stay small

**Set up the project:**
- [x] Git repo (github.com/sharyarnaveed/satellite-segmentation) + Python virtual environment `.venv`
- [x] `requirements.txt` (numpy, pillow, pandas, shapely, scipy, requests, matplotlib, torch, torchvision, segmentation-models-pytorch, albumentations, scikit-image)
- [x] Get LoveDA locally: `Train.zip` (4.0 GB) + `Val.zip` (2.4 GB) from Zenodo in `data/loveda/`, every file CRC-checked OK. `LoveDAData` reads 2,522 urban + rural images straight from the zip (no extract). First Train.zip was corrupted by two wget runs writing the same file: only ever run one download per file
- [x] `.gitignore` for `data/`, `models/`, `outputs/`, `.venv/`, `*.pt` (big files stay out of git)

**Turn notebook cells into files:**
```
house_segmentation/                    (✅ = exists and tested, ⏳ = still to do)
  config.py        ✅ paths, areas, label/pseudo settings, resource limits
  data/            ✅ islamabad/ (images, masks, footprints, previews, tiles), cache/esri/, loveda/ (Train.zip, Val.zip)
  models/          ✅ r2_best.pt, r3_best.pt
  outputs/         ✅ fmc_scores.csv, FMC error maps, r3/ (training curves), FMC/ + F-7/ (masks, GeoJSON, check pictures, site map PNG/PDF/GeoJSON, FMC alignment check)
  src/
    classes.py     ✅ LOVEDA_TO_OURS, CLASS_NAMES, CLASS_COLORS, LoveDA class shares
    resources.py   ✅ CPU/GPU limits (nice, threads, 5 GB GPU cap)
    imagery.py     ✅ Esri download (get_esri_image) with tile cache, tile math
    labels.py      ✅ Google buildings (streamed), Overpass helper, OSM roads + places, base masks
    pseudo.py      ✅ pseudo-labels: confidence + TTA + green/grass rules
    model.py       ✅ build/load U-Net, loss (CE + Dice), class weights
    predict.py     ✅ predict_big (sliding window), stretch, binary_scores
    postprocess.py ✅ clean masks: small blobs, building holes, streets in empty plots
    vectorize.py   ✅ polygons, square buildings, road centre lines + widths, GeoJSON
    render.py      ✅ site map drawing (A4), map GeoJSON
    attributes.py  ✅ road types + names, building use (OSM, land use, size rule)
    viz.py         ✅ result picture, mask previews, tile overlays, FMC error maps, learning curves, vector check (roads by type, buildings by use)
    datasets.py    ✅ transforms, IslamabadTiles, LoveDAData (from zip)
    train.py       ✅ training loop, IoU, early stopping, checkpoints, resume
  scripts/
    make_islamabad_data.py  ✅ Step 1 (images, buildings, roads, masks; skips what exists)
    test_fmc.py             ✅ run a model on FMC, compare with Kaggle numbers
    make_pseudo_labels.py   ✅ Step 4
    make_tiles.py           ✅ Step 5
    eval_fmc.py             ✅ Building/Road IoU on FMC vs Google/OSM -> outputs/fmc_scores.csv
    predict_area.py         ✅ Phase 6.1 predict + clean an area
    make_vectors.py         ✅ Phase 6.2 + 7 mask -> GeoJSON, road types, spur filter, building use
    render_map.py           ✅ Phase 6.3 site map (A4 PNG + PDF + map GeoJSON)
```
- [x] Each step from the notebooks moves into the matching file, tested one at a time. `scripts/test_fmc.py` with `r2_best.pt` gives **exactly** the Kaggle FMC numbers (plain + stretch, 0.0 points difference), peak GPU 0.57 GB. Training code (`train.py`, datasets) moved and tested too (see Phase 4 test run)

## Phase 5: Check the results
- [x] IoU on the test area FMC for the classes that have labels there (Building, Road): `scripts/eval_fmc.py`, `outputs/fmc_scores.csv`
- [ ] IoU for the other classes (Forest, Grass, Vacant, Water): needs the hand-labeled tiles (Phase 1)
- [x] Side-by-side: satellite | hits / extras / misses per class (`outputs/fmc_*_errors.png`) and satellite | raw | cleaned mask (`outputs/FMC/r3_clean_check.jpg`)
- [x] ~~Compare against our old rule-based V4 masks~~ can't: the V4 code was lost with the old notebook
- [x] Note the common mistakes: R2 calls shadows Water; R3 with contrast stretch calls bare ground Building; R3 finds only one carriageway of the dual main road (the other = Other); unpaved streets in empty plots come out as Other strips; attached house rows merge into one block; building outlines spill over shadows / yards (FMC median 321 m² vs Google 117 m²); leafy sectors: road lines get short spurs into tree gaps

## Phase 6: Plug into our existing pipeline
- [x] Run the model on a full sector with **sliding window + overlap** (`predict_big`, 1024 window, 256 overlap) (avoids ugly seams at tile edges)
- [x] **Step 6.1 predict + clean** (`scripts/predict_area.py`, `src/postprocess.py`, settings in `config.py`): `r3_best.pt` on the plain image, then remove patches below a minimum area (Building 15 m², Road/Forest/Grass/Water 30 m², Vacant 50 m²; refilled from neighbours) + fill building holes < 25 m². FMC: IoU unchanged (Building 0.447, Road 0.378) but pieces drop a lot (Building 247 -> 155, Road 303 -> 98, Vacant 256 -> 101). Tested shaving building edges (opening r = 1-3 px): no precision gain, so off. Output: `outputs/{area}/r3_clean.png` + check picture. Seen: attached house rows merge into one block, inner streets have gaps (needs handling when making road lines)
- [x] **Step 6.2 masks -> vectors -> GeoJSON** (`scripts/make_vectors.py`, `src/vectorize.py`, settings `VEC_*` / `ROAD_*` in `config.py`; added `scikit-image`): area classes -> polygons (OpenCV contours + holes, simplified 0.5 m buildings / 1.5 m others); roads -> smoothed mask -> skeleton -> traced lines, spurs cut, gaps <= 20 m bridged if straight ahead and not through buildings, width per line from the distance transform. Web-Mercator pixel -> lat/lon. FMC: 612 features in 0.6 s (155 buildings, 101 vacant, 39 grass, 224 road lines + 84 bridges, 13.7 km), road width median 6 m / p90 17 m. Round trip GeoJSON -> pixels vs mask IoU: Building 0.97, Vacant 0.97, Water 0.94, Grass 0.90 (small patches lose most to simplifying). Output `outputs/{area}/r3_site.geojson` + `r3_vectors_check.jpg`
- [x] **Step 6.2 fixes:** (1) **unpaved streets**: long thin Other strips (3-12 m wide, >= 40 m long, >= 60% Vacant on their sides) -> Road in cleaning (FMC Road IoU 0.378 -> 0.381, recall 0.58 -> 0.61; looser versions tested and rejected: they turned road verges / gaps between houses into roads), plus joining two road ends that face each other up to 60 m apart -> NW streets now long lines; (2) **wobbly roads**: simplify by 30% of road width + Chaikin smoothing, thin holes inside roads (strip between carriageways, <= 12 m) filled; (3) **buildings**: blobs split at narrow necks (watershed, 155 -> 213 buildings) and outlines squared (rotate to main direction, edges snapped to right angles, jogs < 1.5 m removed; median 6 corners). Squared buildings vs Google: IoU 0.437 (blobby mask 0.447) -> tidier at almost no cost; (4) **Vacant** drawn as a faint fill without outline in the check picture (same style planned for the map)
- [x] **Leafy sectors (F-7): short dead-end spurs** where tree gaps / driveways notch the road edge. Geometric pruning tried first (cut dead ends shorter than 1-3x the parent road's width, or than 2-4x their own width, or only when sticking out sideways): every setting removed real road as fast as junk (F-7 OSM roads covered 69.9% -> 58-66%), because broken pieces of tree-covered streets look the same as bulges in the mask. Reverted. **OSM decides instead** (`drop_unmapped_spurs` in `src/attributes.py`, `ROAD_UNMAPPED_SPUR_M` / `ROAD_OSM_NEARBY_M` / `ROAD_SPUR_TIP_M` / `ROAD_EDGE_M`): a dead end < 30 m with no OSM match, whose free end is > 8 m from any OSM road and not at the image edge, is dropped where OSM has roads within 50 m (areas without OSM roads keep everything). F-7: 155 dropped, our road length > 10 m from OSM 2.34 -> 1.54 km, OSM roads covered 69.9% -> 69.1%. FMC: 16 dropped, 0.76 -> 0.66 km, 64.3% -> 64.2%
- [ ] Still open after the fixes: the dual main road's second carriageway is missing in the mask (model labels it Other; needs better road labels / Round 4), attached house rows stay one block (needs instance separation, below)
- [x] ~~Open in QGIS~~ (QGIS not installed) **Alignment check in lat/lon** instead: `r3_site.geojson` vs Google buildings + OSM roads, all in metres from lat/lon, plus a shift search (`outputs/FMC/r3_alignment_check.jpg`). Building IoU with no shift **0.438** = the pixel-space 0.437, so our pixel -> lat/lon conversion is correct. **Correction (full-resolution look, prompted by the user):** Google's outlines fit the houses much better than ours: ours merge rows of 10-20 houses into one block, spill over shadows / yards (median 321 m² vs Google 117 m²), squaring makes odd shapes, and we miss 137 of 506 Google buildings. So the IoU gain from shifting (0.471 when ours move 2.25 m W + 3.5 m S) most likely comes from our blobs leaning to the shadow side, **not** from Google being off the image. Our road lines: 82% within 5 m of OSM, best shift (3 m E, 1 m S) points another way, so no consistent road offset; 5% of our road length is > 10 m from any OSM road (unmapped streets)
- [x] **Step 6.3 site map render** (`scripts/render_map.py`, `src/render.py`, styles `MAP_*` in `config.py`): A4 landscape PNG (300 dpi) + PDF + map GeoJSON (`layer` / `type` / `use` / `name`) -> `outputs/{area}/r3_site_map.*`. Map: faint land cover, vacant plots (dashed edge), buildings filled by use, main roads double red line, service orange, streets navy, footpaths dashed grey, street names beside the roads (English / ref; Urdu-only skipped), dashed orange area-of-interest box (400 m), red star "My Site", scale bar. Side panel: title, place, north arrow, legends (Roads, Traced Buildings, Other), location + coordinates, credits (Esri imagery, © OpenStreetMap). Built from the written description: **colours are placeholders until we have the reference image**
- [x] **Google buildings as the map's building layer** (`use_google_buildings` in `src/attributes.py`, switch `BUILDINGS_FROM_GOOGLE` in `config.py`): Google outlines + ours only where Google covers < 30% of them (newer houses). FMC 575 Google + 54 ours, F-7 1294 + 16. Size rule for Commercial now counts touching buildings together (Google splits plazas into shop units). Map credits Google (CC BY 4.0)
- [ ] Bonus: try **building instance separation** (so attached houses become separate polygons), e.g. a 3rd "building edge" class

## Phase 7: Make it look like the reference map
- [x] **Road types** (`src/attributes.py`, run by `scripts/make_vectors.py`, settings `OSM_ROAD_TYPE` / `ROAD_MATCH_*` / `ROAD_MAIN_*` in `config.py`): each road line is matched to the OSM road it runs along (sampled every 2 m, within max(10 m, width/2 + 4 m), direction within 30°, one OSM road covering >= 50% of the line). OSM `highway` -> type: motorway..tertiary (+links) = main, service = service, residential/unclassified/track = street, footway/path/pedestrian/steps = footpath. No match: >= 14 m wide **and** >= 50 m long and 3x longer than wide = main (without the length rule 11 side-street stubs measured at a junction became main), < 3 m = footpath, else street. Unmatched gap bridges take the less important type of the roads they join. OSM roads per area cached in `footprints/osm_roads_{area}.json` (now with `name:en` + `ref`; the training `osm_roads.json` is untouched). FMC: **97% of road length typed from OSM**: main 2.1 km (the two boulevards, OSM `tertiary`), street 12.7 km, footpath 0.4 km (park paths), service 0.04 km. New GeoJSON fields: `road_type`, `name`, `osm_highway`, `osm_id`, `type_from` (osm / width / neighbour). Check picture: main red, service orange, street yellow, footpath white
- [x] Match our road lines to OSM roads when available, and take the `highway` type + `name` from there. Name = `name:en`, else `name`, else `ref` (Urdu-only names in FMC all have `name:en`). Only **14% of FMC road length is named**: OSM has names on just 20 of 158 ways
- [ ] Open question for the reference map: the roads running alongside the boulevards are OSM `residential` -> street. If the reference calls them **service roads**, add a rule (street running parallel to a main road, close by, for most of its length -> service)
- [x] **Building use** (`add_building_use` in `src/attributes.py`, settings `OSM_USE` / `USE_*` in `config.py`): OSM buildings, shops, amenities, offices, land use downloaded per area (`footprints/osm_places_{area}.json`; Google Open Buildings has no use tags). Uses: Religious, Educational, Institutional, Commercial, Under construction, Residential. Order: (1) OSM outlines covering >= 30% of our building, or OSM points within 4 m (tolerance for imprecise outlines and point positions); points alone need **1 per 1000 m²** of building (F-7: merged blocks of ~20 houses turned Commercial from one shop; 43 -> 26 Commercial); (2) the OSM land-use area the building centre is in; (3) **rule**: >= 600 m² and within 25 m of a main road = Commercial; (4) Residential. Most common non-Residential use wins. GeoJSON fields `use`, `use_from` (osm / osm_landuse / rule / default), `name`. Check picture colours buildings by use
  - **F-7** (mature sector, 978 OSM places): Commercial 40 (Jinnah Super + markets), Educational 10, Religious 6, Institutional 1, Residential 96, almost all from OSM
  - **FMC** (new sector): OSM has only 3 places (1 shop 11 m from any building, 2 land-use blocks outside our buildings) -> Commercial 13 by rule (the plazas along both boulevards), Residential 200 by default. Mosques / schools in FMC can't be found without tags: check against the reference map
  - Note: merged house blocks (see instance separation) limit this: a use applies to the whole blob
- [ ] Optional later: extra model classes for **under construction** and **vacant plot**
- [ ] Renderer styling to match the reference: done from the written description (double-line main roads, labels along streets, legend Roads + Traced Buildings, location text bottom-right); **exact colours / layout still need the reference image**
- [x] Export as PNG + PDF (A4 landscape) + GeoJSON with `type` / `use` / `name` columns

## Phase 8: One-click function
- [x] `make_site_map(lat, lon)` in `scripts/make_site_map.py --lat --lon [--name] [--size]`: image -> model -> vectors (Google + ours, OSM types / use) -> map, all in `outputs/{name}/site_*`. Any lat/lon; a new place streams its Google buildings once (`footprints/google_buildings_{name}.csv`). FMC: 20 s, same mask as the step-by-step scripts
- [ ] Test on Faisal Margalla City (33.68956, 72.81538) and compare side by side with the reference map

## Phase 9: Test on new places
- [ ] Faisal Margalla City (test area, never trained on; map made: `outputs/FMC/r3_site_map.png`, needs comparing with the reference)
- [ ] One more sector the model never saw (e.g. G-10 / F-10; G-11 = val and E-11 = train, so they don't count)
- [x] F-7 run end-to-end (a training area, used to test OSM attributes: 978 OSM places, road names on 50% of road length)
- [ ] Write down where it works and where it fails

## Phase 10: Production-grade + web app
- [x] (moved to Phase 4B) Clean the notebook into Python files
- [ ] **Production check:** time each step of `make_site_map` (image, model, vectors, map) and GPU memory; decide what needs speeding up
- [ ] Export the trained model to **ONNX** (runs without PyTorch, faster, works on CPU), only if the check says the model step is slow
- [ ] **Backend (FastAPI)** in `api/`: route that runs `make_site_map(lat, lon, size)` as a background job, job status / progress, serves the map PNG, PDF and GeoJSON, plus class / category counts
- [ ] **Web app (React)** in a separate `web/` folder:
  1. user types coordinates **or** clicks a spot on the map to pick the site
  2. user enters the area (side length in metres)
  3. run -> progress -> show the site map
  4. optional: show the categories (Building, Road, Forest, Grass, Vacant, Water, Other; counts / areas, toggle layers)
  5. option to print the sheet (A4 PDF) and download GeoJSON
- [ ] Caching of downloaded tiles, error handling (no internet, no imagery, place outside coverage), logs
- [ ] One job at a time on the GPU (shared machine, 5 GB cap)

### Phase 10 plan: new places (no Google data yet)
Problem: a place outside our cached areas streams Google's whole region file (**1.3 GB** gzip for cell `38d`) and keeps only that site's buildings. This takes a few minutes, it happens again for every new place, and `GOOGLE_S2_TOKEN` is fixed to `38d`, so places in another S2 cell get the wrong file.

- [ ] **Know if a place is new:** before running, check whether its box is already covered by a cached Google file (our 7 areas, earlier sites). The API returns `new_site: true/false`
- [ ] **Show the user** when it's new: *"New site: getting Google building data for accuracy (first time only, a few minutes)"* with a live % from the stream (it already prints % every 50 MB; send that to the job status instead), then the normal steps
- [ ] **Stream once per region, not once per place:** while streaming, keep every building in a bigger box (Islamabad + Rawalpindi), not just the site, in one cache file. Then every later site in that box is instant
- [ ] **Right file for any place:** work out the S2 level-4 cell token from lat/lon instead of the fixed `38d`
- [ ] **Run steps that don't need Google first:** image + model run while Google streams, so the user waits less
- [ ] If Google has no data / download fails: still make the map with our model's buildings only, and tell the user ("lower accuracy: Google buildings not available")

Job progress the web app shows, in order:
1. *New site: getting Google building data for accuracy* (only for new places, with %)
2. Downloading satellite image
3. Running the model
4. Roads, buildings and names (OSM + Google)
5. Drawing the map -> done: map, categories, Print sheet, GeoJSON

### Phase 10 order of work
1. Production check (timings, GPU memory) on FMC (cached) and one new place
2. Google data for new places (plan above)
3. Backend `api/` (FastAPI): jobs, progress, files, categories
4. Frontend `web/` (React + Vite + Leaflet): pick location, area, progress, map, categories, print
5. Error handling, area size limit, logs

## Phase 11: Rural / desert houses and huts
Goal: find small houses in deserts and rural land, houses in shadow, and huts. **Test location: 24.389797, 70.759353** (Tharparkar, Sindh), never trained on.

r3 on the test location (2026-12-10): zoom 18 (0.54 m/px) -> 87% Vacant, **0% Building** (misses every hut, fence ring and small house). Zoom 19 doesn't exist there: Esri sends grey "Map data not yet available" tiles and r3 calls 84% of them Building. A hut is a round dark/grey disc 4–6 m across (8–12 px), in groups inside thorn-fence rings, often next to trees; trees and wells look almost the same.

- [x] **1. Missing-imagery check** (2026-12-10, `src/imagery.py`, `src/sitemap.py`, `api/main.py`, `config.py`)
  - `best_zoom()`: asks Esri's tilemap (`ESRI_TILEMAP_URL`, 32 x 32 tiles per request) for the highest zoom from `ZOOM` 18 down to `MIN_ZOOM` 17 that covers the whole site. Tilemap unreachable -> use 18 (the tile check below still catches gaps)
  - Grey placeholder tiles spotted by colour (`is_nodata_tile`: >80% grey-204; placeholder 97.6%, real tiles at most 0.4% over all 1,292 cached tiles) or HTTP 404: never cached (old cached ones deleted on read); any missing tile -> `NoImageryError`
  - `make_site_map`: zoom chosen first (no imagery -> error after ~0.6 s, before any download); zoom 17 -> warning "Lower detail ... small houses and huts may be missed"; result has `zoom` + `m_per_px`. API shows the `NoImageryError` message as is
  - Tested: Thar zoom 19 coverage 0 -> 18, 18 -> 18 (image identical to before); FMC 19/18 -> 19/18; ocean (-30, 80) -> "No satellite imagery for this place"; direct zoom-19 Thar download -> error, 0 tiles cached; full FMC map unchanged (575 Google + 56 ours, 10 s); FMC forced to zoom 17 -> map made + warning
  - Removed the 100 grey zoom-19 tiles cached by the first Thar probe
  - Found: the web app already ran at Thar on Dec 9 (`outputs/web/24.38980_70.75935_550m`: 17 Google buildings; `24.40104_70.77503_1000m`: 114 Google + 3 ours), so Google data for that area is cached -> useful for step 2
- [ ] **2. Desert / rural data from Thar + Africa** (LoveDA has none: all Chinese cities)
  - [ ] Open Cities AI Challenge (hand-made African building labels, drone images shrunk to 0.54 m/px). Confirm license (CC BY 4.0 vs ODbL)
  - [ ] 3–4 Sahel / East Africa hut-village boxes with Esri + Google Open Buildings (existing pipeline)
  - [ ] Thar boxes (Mithi, Islamkot, Chachro, Nagarparkar side): train + 1 val box; test location kept out
  - [ ] Count how many huts Google has; try a confidence cut below 0.70 if needed; OSM tracks; stricter pseudo-label rules (tree/hut doubt -> ignore)
  - [ ] Only if non-commercial: RAMP (CC BY-NC 4.0, rural buildings) + OpenEarthMap (CC BY-NC-SA, bareland / rangeland)
- [ ] **3. Hand-label ~20 tiles** at the test location (huts, houses, trees, wells): the honest score
- [ ] **4. Small and shaded objects:** train + predict at 2x scale, shadow / darkening augmentation, more loss weight on small buildings, lower building cleanup minimum (now 15 m², hut 12–28 m²)
- [ ] **5. Round 4:** Islamabad + Thar + Africa + LoveDA rural (5 GB cap). Score on Thar test tiles; FMC / G-11 must not get worse
- [ ] **6. Map:** round building < ~40 m² -> "Hut" (by shape, still the Building class), drawn as a circle, hut + compound counts in categories
- **Decisions needed:** huts by shape (proposed) or own model class; commercial (open licenses only) or non-commercial (+ RAMP, OpenEarthMap)
- Sources: see README, "Next: rural / desert houses and huts"

---

### Current status
- Done earlier (old notebook, code lost): patch classifier (EuroSAT V2), rule-based masks V2–V4, mask-to-vector, site map renderer, GeoJSON export
- Done (Kaggle): LoveDA setup, Round 1 (urban, 5 classes, best mIoU 0.515), Round 2 (urban + rural, 7 classes, best mIoU 0.493 at epoch 17)
- Done: Islamabad data: 7 areas of imagery, Google building + OSM road base masks
- Done: Round 2 tested on FMC: better than Round 1 (roads, stable with contrast), still misses many houses
- Done (local, DGX Spark): moved to a VS Code project; Islamabad data rebuilt locally (low-resource); GPU set up with a 5 GB cap; `r2_best.pt` reproduces Kaggle FMC results exactly; pseudo-labels for the 6 training areas (with green/grass rule)
- Done: Round 3 (G-11 mIoU 0.620, FMC Building 0.447 / Road 0.379), predict + clean, masks -> GeoJSON with street / smoothing / square-building fixes
- Done (2026-12-09): imagery license checked (Esri use not covered, **decision needed**); alignment check (conversion correct, Google outlines better than ours); road types + names from OSM; leafy-sector spur filter; building use from OSM + size rule; site map renderer (A4 PNG + PDF + map GeoJSON) for FMC and F-7; Google outlines as the map building layer (+ ours where Google has none)
- Waiting on the user: imagery license decision (Phase 1), FMC reference map image (colours / layout, service-road question)
- **Next up (in this order):**
  1. ~~Download `r2_best.pt` + the `islamabad_dataset` output from Kaggle~~ ✅ (dataset rebuilt locally)
  2. ~~Phase 4B: set up the VS Code project, move the notebook code into files, check with `scripts/test_fmc.py`~~ ✅
  3. ~~Pseudo-label the unknown pixels with `r2_best.pt` (confident only, rest = ignore)~~ ✅
  4. ~~Cut Islamabad 512 tiles (val = G-11, test = FMC), FMC baseline, training code + test run~~ ✅ (FMC to beat: Building 0.42 / Road 0.27 with stretch)
  5. ~~Round 3: fine-tune on Islamabad tiles + LoveDA~~ ✅ (G-11 mIoU 0.620)
  6. ~~Test on FMC again~~ ✅ R3 plain: Building 0.447 / Road 0.379 (R2: 0.422 / 0.272) ← beats Round 2
  7. ~~Phase 6.1-6.2: predict + clean, masks -> GeoJSON, fixes (streets, smoothing, square buildings)~~ ✅
  8. ~~Imagery license check~~ ✅ (problem found, **decision needed**, see Phase 1) + ~~GeoJSON alignment check~~ ✅ (lat/lon conversion correct; Google outlines fit houses better than ours)
  9. ~~Phase 7: road types (OSM match for `highway` + `name`, else from width)~~ ✅ (97% from OSM on FMC)
  10. ~~Phase 7: building use from OSM tags (default Residential)~~ ✅ (F-7 from OSM; FMC mostly rule + default, OSM nearly empty there)
  10b. ~~Leafy-sector road spurs~~ ✅ (dropped with OSM's help; geometric pruning tried and rejected)
  11. ~~Phase 6.3 + 7 styling: `render_map.py` -> PNG + A4 PDF + GeoJSON with `type` / `use` / `name`~~ ✅ (colours placeholder until the reference image)
  11b. ~~Google buildings as the map's building layer, our model only where Google has none (newer houses)~~ ✅ (FMC 575 Google + 54 ours, F-7 1294 + 16)
  12. ~~Phase 8: `make_site_map(lat, lon)`~~ ✅ (FMC side-by-side with the reference still needs the reference image)
  13. Phase 9 ← **next**: test on a sector never used in training or val (e.g. G-10 / F-10; G-11 = val, E-11 = train)
  13b. Phase 11 (rural / desert / huts): step 1 (missing-imagery check) ✅; next = step 2 (Thar + Africa data), waiting on the two decisions
  14. Only if still weak: hand-labeled tiles, Round 4 (fixes above), **OpenEarthMap** (5000 images, 44 countries, 0.25-0.5 m, 9.1 GB on Zenodo)
