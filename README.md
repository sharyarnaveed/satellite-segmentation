# satellite-segmentation

Turn a satellite image of Islamabad into a clean site map (like a QGIS map) with buildings, roads, trees, grass, empty plots and water.

## What we are doing

We train a model that looks at every pixel of a ~0.5 m satellite image and gives it one of 7 classes:

`0 Other · 1 Building · 2 Road · 3 Forest · 4 Grass · 5 Vacant · 6 Water`

Then we turn those pixels into polygons and lines and draw the final map + GeoJSON.

```
Satellite image -> model -> pixel mask -> polygons / lines -> site map (PNG, PDF) + GeoJSON
```

Goal: one function, `make_site_map(lat, lon)`.

## How we are doing it

1. **Model:** U-Net with a pretrained ResNet34 encoder (`segmentation_models_pytorch`), loss = Cross-Entropy + Dice.
2. **Round 1-2 (done):** trained on **LoveDA** (labeled satellite images from China). Works, but misses many houses in Islamabad because the images look different.
3. **Islamabad data:** Esri imagery for 7 areas (F-7, F-8, G-9 edge, G-11, I-8, E-11, FMC).
   - Buildings from **Google Open Buildings**, roads from **OpenStreetMap**.
   - Everything else is unknown at first.
4. **Pseudo-labels:** the Round 2 model fills the unknown pixels, only where it is sure.
   - The model can't see lawns, so a simple green + smooth rule marks Grass.
   - Anything unsure is ignored in training.
5. **Round 3 (next):** fine-tune the Round 2 model on Islamabad tiles mixed with some LoveDA.
6. **Test:** FMC is never used for training. It is our final exam.

## Why this approach

- **Pixel model instead of color rules:** our old hand-made color rules broke easily (shadows, haze, seasons). A trained model learns these itself.
- **Start from LoveDA, then fine-tune:** we have no hand-labeled Islamabad data. LoveDA teaches the basics, and Islamabad data fixes the local look.
- **Free labels from Google + OSM:** no hand-labeling needed for buildings and roads.
- **Pseudo-labels with "ignore":** a wrong label is worse than no label, so we only keep confident ones.
- **Small resource use:** this runs on a shared machine, so the GPU is capped at 5 GB, CPU runs at low priority, and big files are streamed rather than saved.

## Project layout

```
config.py          all settings: areas, paths, thresholds, resource limits
src/
  imagery.py       download Esri tiles (cached)
  labels.py        Google buildings, OSM roads, base masks
  pseudo.py        pseudo-labels (model + green/grass rule)
  model.py         U-Net, loss, load checkpoints
  predict.py       predict big images (sliding window), contrast stretch, scores
  postprocess.py   clean predicted masks (specks, holes, streets in empty plots)
  vectorize.py     masks -> polygons (square buildings) + road centre lines -> GeoJSON
  datasets.py      transforms, Islamabad tiles, LoveDA (from zip)
  train.py         training loop, IoU, early stopping, checkpoints
  resources.py     CPU / GPU limits
  classes.py       class names, colors, LoveDA mapping
  viz.py           result pictures
scripts/
  make_islamabad_data.py   build Islamabad images + masks
  make_pseudo_labels.py    fill unknown pixels
  make_tiles.py            cut 512 x 512 tiles (train / val = G-11)
  eval_fmc.py              Building + Road IoU on FMC vs Google/OSM
  predict_area.py          predict + clean one area
  make_vectors.py          cleaned mask -> GeoJSON + check picture
  test_fmc.py              run a model on FMC and save the result
TASKS.md           full checklist and progress
```

`data/`, `models/` and `outputs/` are not in git (too big).

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # DGX Spark / CUDA 13
.venv/bin/pip install -r requirements.txt

.venv/bin/python scripts/make_islamabad_data.py   # 1. images + base masks
.venv/bin/python scripts/make_pseudo_labels.py    # 2. pseudo-labels (needs models/r2_best.pt)
.venv/bin/python scripts/make_tiles.py            # 3. 512 x 512 tiles
.venv/bin/python src/train.py --tag r3            # 4. fine-tune (add --loveda 200 to mix in LoveDA)
.venv/bin/python scripts/eval_fmc.py --model models/r3_best.pt --tag r3   # 5. score on FMC
.venv/bin/python scripts/predict_area.py --area FMC      # 6. predict + clean
.venv/bin/python scripts/make_vectors.py --area FMC      # 7. GeoJSON (outputs/FMC/r3_site.geojson)
```

LoveDA (for training): download `Train.zip` and `Val.zip` from [Zenodo](https://zenodo.org/records/5706578) into `data/loveda/`.

## Status

- Done: Round 1 + 2 on LoveDA, Islamabad dataset, project moved from Kaggle, pseudo-labels, tiles, training code.
- Round 3 (fine-tuned on Islamabad + LoveDA) on FMC: Building IoU 0.45, Road IoU 0.38 (Round 2: 0.42 / 0.27).
- Masks -> GeoJSON works: square buildings, road centre lines with widths.
- Site map: buildings from Google Open Buildings outlines + our model where Google has none (newer houses); road types, names, building use from OSM.
- Next: one-click `make_site_map(lat, lon)`.
- Next: web app (React in `web/`, FastAPI in `api/`): pick a location, set the area, see the map and categories, print the sheet.

See [TASKS.md](TASKS.md) for details.
