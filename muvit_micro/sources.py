"""Dataset sources -> list of records (see data.py) + class names."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .data import IMG_EXTS

HUBMAP_ORGANS = ["kidney", "largeintestine", "lung", "prostate", "spleen"]
HUBMAP_FTU = {
    "kidney": "glomerulus",
    "largeintestine": "crypt",
    "lung": "alveolus",
    "prostate": "glandular acinus",
    "spleen": "white pulp",
}


def find_root(root: str | Path, marker: str) -> Path:
    """Return the folder under `root` (depth <= 3) that contains `marker`."""
    root = Path(root)
    if (root / marker).exists():
        return root
    for p in sorted(root.glob("*/" + marker)) + sorted(root.glob("*/*/" + marker)) + sorted(root.glob("*/*/*/" + marker)):
        return p.parent
    raise FileNotFoundError(f"{marker} not found under {root}")


def hubmap_records(root: str | Path, binary: bool = False):
    """Kaggle 'hubmap-organ-segmentation': train.csv (id, organ, img_height, img_width, rle, ...)
    + train_images/<id>.tiff.  Label = FTU of the image's organ -> class id 1..5."""
    root = find_root(root, "train.csv")
    img_dir = root / "train_images"
    records = []
    csv.field_size_limit(2**31 - 1)  # RLE strings are longer than the default 131072 chars
    with open(root / "train.csv", newline="") as f:
        for row in csv.DictReader(f):
            organ = row["organ"].strip().lower().replace(" ", "")
            img = None
            for ext in (".tiff", ".tif", ".png"):
                if (img_dir / f"{row['id']}{ext}").exists():
                    img = img_dir / f"{row['id']}{ext}"
                    break
            if img is None:
                continue
            records.append({
                "image": str(img), "mask": None, "rle": row.get("rle", ""),
                "shape": [int(row["img_height"]), int(row["img_width"])],
                "class_id": 1 if binary else HUBMAP_ORGANS.index(organ) + 1,
                "group": organ,
                "pixel_size": float(row.get("pixel_size") or 0) or None,
                "id": row["id"],
            })
    if not records:
        raise FileNotFoundError(f"no images found in {img_dir}")
    names = ["background", "FTU"] if binary else ["background"] + [f"{o}:{HUBMAP_FTU[o]}" for o in HUBMAP_ORGANS]
    return records, names


# ---- generic folder of images + binary PNG masks (e.g. Fluorescent Neuronal Cells)
MASK_HINTS = ("mask", "label", "gt", "annot", "ground")


def _norm_stem(stem: str) -> str:
    s = stem.lower()
    s = re.sub(r"[_\-\s]*(mask|masks|label|labels|gt|annotation|annot)$", "", s)
    s = re.sub(r"^(mask|label|gt)[_\-\s]*", "", s)
    return s


def folder_records(root: str | Path):
    root = Path(root)
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    masks, images = {}, {}
    for p in files:
        key = _norm_stem(p.stem)
        if any(h in str(p.relative_to(root)).lower() for h in MASK_HINTS):
            masks.setdefault(key, p)
        else:
            images.setdefault(key, p)
    recs = [{"image": str(images[k]), "mask": str(masks[k]), "class_id": 1, "group": "all"} for k in sorted(images) if k in masks]
    if not recs:
        raise FileNotFoundError(f"No image/mask pairs found under {root} ({len(images)} images, {len(masks)} masks)")
    return recs, ["background", "foreground"]


def get_records(dataset: str, root, binary: bool = False):
    if dataset == "hubmap":
        return hubmap_records(root, binary)
    if dataset == "folder":
        return folder_records(root)
    raise ValueError(f"unknown dataset {dataset}")
