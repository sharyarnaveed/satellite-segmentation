# House & Land-Cover Detection Model: Task List

**Goal:** train a model that looks at a high-detail satellite image of Islamabad (F-7, Faisal Margalla City, etc.) and marks every pixel as **Building, Road, Forest, Grass, Vacant, Water, or Other** (7 classes). Then we turn those marks into clean polygons and lines and draw the QGIS-style site map + GeoJSON, like we already do.

**Big change from before:** the old notebook (EuroSAT V2) gives **one label per 640 m square**. That's way too coarse for houses. Now we want **one label per pixel** on ~0.5 m imagery. That kind of model is called **semantic segmentation** (U-Net style). Our hand-tuned color rules from V2–V4 get replaced by the trained model, and the rest of the pipeline (Step 3 + Step 4) stays.

```
Satellite image -> [trained model] -> pixel masks -> polygons/lines -> site map + GeoJSON
                   (replaces our HSV rules)        (already built)    (already built)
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
| Building shapes | our trained model |
| Road shapes | our trained model |
| Road type (main / service / street / footpath) | measured road width from the mask, plus OSM `highway` tag when available |
| Building use (residential, commercial...) | **can't be seen reliably from above**, so: OSM/Google tags + simple rules (size, near main road), default = Residential |
| Street names | OSM `name` tags (the image has no text) |
| Under construction / vacant plot | could be an extra model class later (bare soil inside plot) |

---

## Phase 0: Setup
- [x] New Kaggle notebook `house_segmentation`. In the right panel: Accelerator -> **GPU T4 x2** (or P100), **Internet -> On** (needs a phone-verified account)
- [x] Install `segmentation-models-pytorch`, `torchgeo`, `rasterio`, `geopandas`, `shapely`, `albumentations`
- [x] Save files to `/kaggle/working/` (only this folder is kept, about 20 GB). Everything else is lost when the session ends
- [ ] Use **Save Version -> Save & Run All** for long training runs, so it runs in the background and keeps the outputs
- [ ] Turn processed tiles and trained models into a **Kaggle Dataset**, then attach them with **Add Data** next time instead of rebuilding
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
- [ ] Check the imagery license (Esri World Imagery has use terms). If it's a problem, switch to a source that allows training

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
- [ ] Round 3: **fine-tune** `r2_best.pt` on Islamabad tiles (Google buildings + OSM roads + pseudo-labels), mixed with some LoveDA, stronger contrast/brightness augmentation, early stopping
- [ ] Always save/download the best model of each round (Kaggle wipes `/kaggle/working` when a session ends; Round 1 `best.pt` was lost this way)

## Phase 4B: Move from Kaggle to VS Code
Why: notebooks got messy (old cells, lost variables after restarts, files wiped). A proper project with Python files is easier to rerun, debug, and later turn into the desktop app.

**Bring these over from Kaggle first:**
- [x] Download `r2_best.pt` (now in `models/r2_best.pt`)
- [x] ~~Download `islamabad/` output~~ lost on Kaggle, rebuilt locally instead (see Phase 1)
- [x] Download both notebooks (`house-segmentation (2).ipynb`, `islamabad-dataset.ipynb`) as a reference for the code

**Decide where training runs (VS Code is just the editor):**
- [x] **Option A chosen:** DGX Spark (NVIDIA GB10, ~130 GB memory shared with the whole machine, CUDA 13, aarch64). PyTorch 2.14.1+cu130
- [ ] ~~Option B: Kaggle/Colab~~ not needed
- [x] **Resource limits (shared machine)**, all in `config.py`, applied by `src/resources.py`: GPU memory cap **5 GB** (tested: blocks above), won't start with < 8 GB free, CPU `nice 10` + 4 threads, batch 4, 2 data workers, mixed precision. A 10 GB GPU test got killed by something outside our session, so stay small

**Set up the project:**
- [ ] Git repo (not created yet) + Python virtual environment `.venv` (done)
- [x] `requirements.txt` (numpy, pillow, pandas, shapely, scipy, requests, matplotlib, torch, torchvision, segmentation-models-pytorch, albumentations)
- [ ] Get LoveDA locally: `Train.zip` downloading from Zenodo into `data/loveda/` (wget, not finished yet), needed for Round 3 mixing (`--loveda N`). Val.zip not needed (val = G-11)
- [x] `.gitignore` for `data/`, `models/`, `outputs/`, `.venv/`, `*.pt` (big files stay out of git)

**Turn notebook cells into files:**
```
house_segmentation/                    (✅ = exists and tested, ⏳ = still to do)
  config.py        ✅ paths, areas, label/pseudo settings, resource limits
  data/            ✅ islamabad/ (images, masks, footprints, previews), cache/esri/   ⏳ LoveDA
  models/          ✅ r2_best.pt   ⏳ r3_best.pt
  outputs/         ✅ result pictures (fmc_r2_plain.png, fmc_r2_stretch.png)
  src/
    classes.py     ✅ LOVEDA_TO_OURS, CLASS_NAMES, CLASS_COLORS, LoveDA class shares
    resources.py   ✅ CPU/GPU limits (nice, threads, 5 GB GPU cap)
    imagery.py     ✅ Esri download (get_esri_image) with tile cache, tile math
    labels.py      ✅ Google buildings (streamed), OSM roads (Overpass), base masks
    pseudo.py      ✅ pseudo-labels: confidence + TTA + green/grass rules
    model.py       ✅ build/load U-Net, loss (CE + Dice), class weights
    predict.py     ✅ predict_big (sliding window), stretch
    viz.py         ✅ result picture, mask previews, tile overlays, FMC error maps, learning curves
    datasets.py    ✅ transforms, IslamabadTiles, LoveDAData (from zip; untested until the download finishes)
    train.py       ✅ training loop, IoU, early stopping, checkpoints, resume
  scripts/
    make_islamabad_data.py  ✅ Step 1 (images, buildings, roads, masks; skips what exists)
    test_fmc.py             ✅ run a model on FMC, compare with Kaggle numbers
    make_pseudo_labels.py   ✅ Step 4
    make_tiles.py           ✅ Step 5
    eval_fmc.py             ✅ Building/Road IoU on FMC vs Google/OSM -> outputs/fmc_scores.csv
```
- [x] Each step from the notebooks moves into the matching file, tested one at a time. `scripts/test_fmc.py` with `r2_best.pt` gives **exactly** the Kaggle FMC numbers (plain + stretch, 0.0 points difference), peak GPU 0.57 GB. Training code (`train.py`, datasets) moved and tested too (see Phase 4 test run)

## Phase 5: Check the results
- [ ] IoU per class on the Islamabad test tiles
- [ ] Side-by-side: satellite image | real mask | model mask
- [ ] Compare against our old rule-based V4 masks: is the model actually better?
- [ ] Note the common mistakes (shadows as roads? lawns as trees?) and fix with more labels or tweaks

## Phase 6: Plug into our existing pipeline
- [x] Run the model on a full sector with **sliding window + overlap** (`predict_big`, 1024 window, 256 overlap) (avoids ugly seams at tile edges)
- [ ] Small cleanup: remove tiny blobs, fill holes
- [ ] Feed masks into **Step 3** (polygons for buildings/forest/grass, skeleton lines for roads/paths)
- [ ] **Step 4:** site map render + `f7_extracted_site.geojson`, open in QGIS to check alignment
- [ ] Bonus: try **building instance separation** (so attached houses become separate polygons), e.g. a 3rd "building edge" class

## Phase 7: Make it look like the reference map
- [ ] **Road types:** measure each road's width from the mask (distance transform) and sort into main / service / street / footpath
- [ ] Match our road lines to OSM roads when available, and take the `highway` type + `name` from there
- [ ] **Building use:** pull OSM / Google Open Buildings tags (shop, school, mosque, office...); buildings without tags = Residential
- [ ] Optional later: extra model classes for **under construction** and **vacant plot**
- [ ] Renderer styling to match the reference: double-line main roads, colors from the legend, labels rotated along streets, legend split into Roads + Traced Buildings, location text bottom-right
- [ ] Export as PNG + PDF (A4 landscape) + GeoJSON with `type` / `use` / `name` columns

## Phase 8: One-click function
- [ ] `make_site_map(lat, lon, size_m=800)`: downloads imagery -> runs model -> vectors -> road/building types -> labels -> map + GeoJSON
- [ ] Test on Faisal Margalla City (33.68956, 72.81538) and compare side by side with the reference map

## Phase 9: Test on new places
- [ ] Faisal Margalla City
- [ ] One more sector (e.g. G-11 or E-11) the model never saw
- [ ] Write down where it works and where it fails

## Phase 10: Production-grade + desktop app (later)
- [x] (moved to Phase 4B) Clean the notebook into Python files
- [ ] Export the trained model to **ONNX** (runs without PyTorch, faster, works on CPU)
- [ ] One command / API: `make_site_map(lat, lon)` -> PNG + PDF + GeoJSON
- [ ] Desktop app: **Electron + React** UI (map to pick a location, progress, preview, export buttons)
- [ ] Inference engine: Python backend (FastAPI) bundled with the app, or `onnxruntime-node` directly in Electron
- [ ] Caching of downloaded tiles, error handling (no internet, no imagery), logs
- [ ] Package installers for Windows / Mac / Linux

---

### Current status
- Done: patch classifier (EuroSAT V2), rule-based masks V2–V4, mask-to-vector, site map renderer, GeoJSON export
- Done (Kaggle): LoveDA setup, Round 1 (urban, 5 classes, best mIoU 0.515), Round 2 (urban + rural, 7 classes, best mIoU 0.493 at epoch 17)
- Done: Islamabad data: 7 areas of imagery, Google building + OSM road base masks
- Done: Round 2 tested on FMC: better than Round 1 (roads, stable with contrast), still misses many houses
- Done (local, DGX Spark): moved to a VS Code project; Islamabad data rebuilt locally (low-resource); GPU set up with a 5 GB cap; `r2_best.pt` reproduces Kaggle FMC results exactly; pseudo-labels for the 6 training areas (with green/grass rule)
- **Next up (in this order):**
  1. ~~Download `r2_best.pt` + the `islamabad_dataset` output from Kaggle~~ ✅ (dataset rebuilt locally)
  2. ~~Phase 4B: set up the VS Code project, move the notebook code into files, check with `scripts/test_fmc.py`~~ ✅
  3. ~~Pseudo-label the unknown pixels with `r2_best.pt` (confident only, rest = ignore)~~ ✅
  4. ~~Cut Islamabad 512 tiles (val = G-11, test = FMC), FMC baseline, training code + test run~~ ✅ (FMC to beat: Building 0.42 / Road 0.27 with stretch)
  5. Round 3 ← **next** (after LoveDA `Train.zip` finishes): fine-tune `r2_best.pt` on Islamabad tiles (+ some LoveDA mixed in, stronger contrast augmentation, early stopping), within the 5 GB GPU cap
  6. Test on FMC again, compare with Round 1/2
  7. Only if still weak: add **OpenEarthMap** (5000 images, 44 countries, 0.25-0.5 m, 9.1 GB on Zenodo) and retrain
