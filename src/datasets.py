"""Transforms + datasets: Islamabad tiles and LoveDA (read straight from Train.zip)."""
import zipfile
from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

import config
from src.classes import convert_loveda_mask

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Random changes for training (Round 2 settings)
train_tf = A.Compose([
    A.RandomResizedCrop(size=(512, 512), scale=(0.25, 1.0), ratio=(0.75, 1.33)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.7),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])



def _stretch(img, **kwargs):
    from src.predict import stretch   # imported here: predict.py imports this file
    return stretch(img)


# Round 3: stronger color changes for the hazy / differently lit Islamabad imagery,
# and sometimes the same contrast stretch we use at test time.
train_tf_strong = A.Compose([
    A.RandomResizedCrop(size=(512, 512), scale=(0.25, 1.0), ratio=(0.75, 1.33)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Lambda(image=_stretch, name="stretch", p=0.3),
    A.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.03, p=0.8),
    A.RandomGamma(gamma_limit=(75, 135), p=0.4),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

TRAIN_TF = {"r2": train_tf, "strong": train_tf_strong}

# No random changes for validation / prediction
val_tf = A.Compose([
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


class SegDataset(Dataset):
    """Base: subclasses give load(i) -> (RGB uint8 image, mask in our classes)."""

    def __init__(self, tf):
        self.tf = tf

    def __getitem__(self, i):
        img, mask = self.load(i)
        out = self.tf(image=img, mask=mask)        # same crop/flip for image and mask
        return out["image"], out["mask"].long()


class IslamabadTiles(SegDataset):
    """Tiles cut by scripts/make_tiles.py (masks already in our classes, 255 = ignore)."""

    def __init__(self, split, tf, root=config.ISB_TILES):
        super().__init__(tf)
        self.imgs = sorted((Path(root) / split / "images").glob("*.png"))
        if not self.imgs:
            raise FileNotFoundError(f"No tiles in {root}/{split}; run scripts/make_tiles.py first")
        self.masks = [p.parent.parent / "masks" / p.name for p in self.imgs]

    def __len__(self):
        return len(self.imgs)

    def load(self, i):
        return (np.array(Image.open(self.imgs[i]).convert("RGB")),
                np.array(Image.open(self.masks[i])))


class LoveDAData(SegDataset):
    """LoveDA images read from the zip (no 9 GB extract). Masks converted to our classes."""

    def __init__(self, tf, zip_path=config.LOVEDA / "Train.zip", scenes=("Urban", "Rural")):
        super().__init__(tf)
        self.zip_path, self._zip = zip_path, None
        with zipfile.ZipFile(zip_path) as z:
            names = set(z.namelist())
        self.imgs = sorted(n for n in names if n.endswith(".png") and "/images_png/" in n
                           and any(f"/{s}/" in n for s in scenes))
        self.masks = [n.replace("/images_png/", "/masks_png/") for n in self.imgs]
        missing = [m for m in self.masks if m not in names]
        if missing:
            raise ValueError(f"{len(missing)} LoveDA masks missing in {zip_path}, e.g. {missing[0]}")

    def __len__(self):
        return len(self.imgs)

    def load(self, i):
        if self._zip is None:                      # opened per data worker, not shared
            self._zip = zipfile.ZipFile(self.zip_path)
        with self._zip.open(self.imgs[i]) as f:
            img = np.array(Image.open(f).convert("RGB"))
        with self._zip.open(self.masks[i]) as f:
            mask = convert_loveda_mask(np.array(Image.open(f)))
        return img, mask
