"""Data utilities for MuViT segmentation on microscopy datasets.

Supported datasets (see `sources.py`):
  * hubmap : Kaggle "HuBMAP + HPA - Hacking the Human Body" (hubmap-organ-segmentation).
             351 train images (~3000x3000 TIFF), functional tissue units (FTU) of
             5 organs given as RLE in train.csv -> 6-class semantic segmentation
             (background + FTU of kidney / large intestine / lung / prostate / spleen).
  * folder : any folder with images + binary PNG masks paired by file name
             (e.g. Kaggle nbroad/fluorescent-neuronal-cells).

A dataset is a list of *records* (dicts):
    {"image": path, "mask": png path or None, "rle": str or None, "shape": [H, W],
     "class_id": int, "group": str}
The label of a record is a class map: 0 background, `class_id` where the mask is set.

The core of the module is the multi-resolution crop sampler that MuViT needs:
for levels (1, 4, 8) and crop size S, a sample contains
  level 1 : an S x S crop at full resolution             (fine detail)
  level 4 : a 4S x 4S region downsampled by 4 to S x S    (local context)
  level 8 : an 8S x 8S region downsampled by 8 to S x S   (tissue context)
The regions are nested (level l contains level l-1), and their bounding boxes are
given in world coordinates = pixel coordinates of the (working-resolution) image, as
required by MuViT (shape (L, 2, 2): [[y_min, x_min], [y_max, x_max]]).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image

from muvit.data import MuViTDataset

from . import compat  # noqa: F401  (patches muvit on Python 3.13)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
Image.MAX_IMAGE_PIXELS = None


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
    return (255 * np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)).astype(np.uint8)


def load_image(path: str, scale: float = 1.0) -> np.ndarray:
    """Load an image as uint8 (H, W, 3), optionally rescaled (area interpolation)."""
    path = str(path)
    if path.lower().endswith((".tif", ".tiff")):
        import tifffile

        arr = np.asarray(tifffile.imread(path))
        arr = np.squeeze(arr)
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.moveaxis(arr, 0, -1)  # CHW -> HWC
    else:
        img = Image.open(path)
        if img.mode not in ("RGB", "L", "I;16", "I"):
            img = img.convert("RGB")
        arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    arr = _to_uint8(arr[..., :3])
    if scale != 1.0:
        h, w = arr.shape[:2]
        arr = np.asarray(Image.fromarray(arr).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BOX))
    return np.ascontiguousarray(arr)


def rle_decode(rle: str, shape, order: str = "F") -> np.ndarray:
    """Decode a Kaggle RLE string ("start length ..." 1-indexed).

    HuBMAP numbers pixels top-to-bottom, then left-to-right (column-major) -> order "F".
    """
    h, w = int(shape[0]), int(shape[1])
    m = np.zeros(h * w, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        s = np.asarray(rle.split(), dtype=np.int64)
        starts, lengths = s[0::2] - 1, s[1::2]
        for st, ln in zip(starts, lengths):
            m[st:st + ln] = 1
    return m.reshape((h, w), order=order)


def load_label(rec: dict, scale: float = 1.0, rle_order: str = "F", binary: bool = False) -> np.ndarray:
    """Class map uint8 (H, W): 0 background, rec['class_id'] (or 1 if binary) foreground."""
    if rec.get("mask"):
        m = np.asarray(Image.open(rec["mask"]).convert("L"))
        m = (m > (127 if m.max() > 1 else 0)).astype(np.uint8)
    else:
        m = rle_decode(rec.get("rle", ""), rec["shape"], rle_order)
    cid = 1 if binary else int(rec.get("class_id", 1))
    m = m * np.uint8(cid)
    if scale != 1.0:
        h, w = m.shape
        m = np.asarray(Image.fromarray(m).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.NEAREST))
    return np.ascontiguousarray(m)


def load_cached(rec: dict, scale: float = 1.0, rle_order: str = "F", binary: bool = False):
    """load_image + load_label with an optional on-disk cache of the rescaled arrays.

    Set the environment variable MUVIT_CACHE_DIR (e.g. /kaggle/working/cache) so that
    big TIFFs are decoded and resized only once and reused by every script/run.
    """
    import hashlib
    import os

    cdir = os.environ.get("MUVIT_CACHE_DIR")
    if not cdir:
        return load_image(rec["image"], scale), load_label(rec, scale, rle_order, binary)
    key = hashlib.md5(f"{rec['image']}|{scale}|{rle_order}|{binary}|{rec.get('class_id')}".encode()).hexdigest()[:16]
    f = Path(cdir) / f"{Path(rec['image']).stem}_{key}.npz"
    if f.exists():
        d = np.load(f)
        return d["img"], d["lab"]
    img, lab = load_image(rec["image"], scale), load_label(rec, scale, rle_order, binary)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + f".tmp{os.getpid()}.npz")
    np.savez(tmp, img=img, lab=lab)
    os.replace(tmp, f)
    return img, lab


# backwards compatible helper (binary PNG mask)
def load_mask(path: str) -> np.ndarray:
    return load_label({"mask": path, "class_id": 1})


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------
def split_records(records, val_frac=0.15, test_frac=0.15, seed=42) -> dict[str, list]:
    """Random split per image, stratified by record['group'] (e.g. organ)."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list] = {}
    for r in records:
        groups.setdefault(r.get("group", "all"), []).append(r)
    out = {"train": [], "val": [], "test": []}
    for g in sorted(groups):
        rs = groups[g]
        idx = rng.permutation(len(rs))
        n_test = int(round(test_frac * len(rs)))
        n_val = int(round(val_frac * len(rs)))
        out["test"] += [rs[i] for i in idx[:n_test]]
        out["val"] += [rs[i] for i in idx[n_test:n_test + n_val]]
        out["train"] += [rs[i] for i in idx[n_test + n_val:]]
    return out


def save_splits(splits: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(splits, f, indent=1)


def load_splits(path) -> dict:
    with open(path) as f:
        sp = json.load(f)
    meta = sp.pop("_meta", None)
    for k, v in sp.items():  # old format: list of [image, mask]
        sp[k] = [r if isinstance(r, dict) else {"image": r[0], "mask": r[1], "class_id": 1, "group": "all"} for r in v]
    if meta is not None:
        sp["_meta"] = meta
    return sp


# ----------------------------------------------------------------------------
# Multi-resolution geometry
# ----------------------------------------------------------------------------
def nested_boxes(H, W, crop, levels, origin, rng: Optional[np.random.Generator] = None):
    """Nested square regions (y0, x0, size) in world coordinates.

    The finest level starts at `origin`. Each coarser level l covers crop*l pixels and
    always contains the previous region. With `rng` the position of each coarser
    region is random (as in the paper), otherwise it is centred on the finer one.
    The image must be at least crop*max(levels) pixels in both dimensions.
    """
    boxes = []
    y0, x0 = origin
    size = crop * levels[0]
    y0 = int(np.clip(y0, 0, H - size))
    x0 = int(np.clip(x0, 0, W - size))
    boxes.append((y0, x0, size))
    for l in levels[1:]:
        py, px, ps = boxes[-1]
        size = crop * l
        lo_y, hi_y = max(0, py + ps - size), min(py, H - size)
        lo_x, hi_x = max(0, px + ps - size), min(px, W - size)
        if rng is not None:
            y = int(rng.integers(lo_y, hi_y + 1))
            x = int(rng.integers(lo_x, hi_x + 1))
        else:
            y = int(np.clip(py + ps // 2 - size // 2, lo_y, hi_y))
            x = int(np.clip(px + ps // 2 - size // 2, lo_x, hi_x))
        boxes.append((y, x, size))
    return boxes


def extract_levels(img: np.ndarray, boxes, crop: int) -> np.ndarray:
    """img (H, W, C) uint8 -> (L, C, crop, crop) float32 in [0, 1] (area downsampling)."""
    out = []
    for (y, x, size) in boxes:
        patch = img[y:y + size, x:x + size].astype(np.float32)
        f = size // crop
        if f > 1:
            patch = patch.reshape(crop, f, crop, f, -1).mean(axis=(1, 3))
        out.append(patch.transpose(2, 0, 1) / 255.0)
    return np.stack(out, 0)


def boxes_to_bbox(boxes) -> np.ndarray:
    return np.array([[[y, x], [y + s, x + s]] for (y, x, s) in boxes], dtype=np.float32)


def pad_to_min(img: np.ndarray, min_size: int, value=0) -> np.ndarray:
    H, W = img.shape[:2]
    ph, pw = max(0, min_size - H), max(0, min_size - W)
    if ph == 0 and pw == 0:
        return img
    pad = ((0, ph), (0, pw)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, pad, mode="constant", constant_values=value)


def _rot_flip_point(y, x, H, W, k, flip):
    """Map a pixel through np.rot90(.., k) followed by an optional left-right flip."""
    for _ in range(k % 4):
        y, x, H, W = W - 1 - x, y, W, H
    if flip:
        x = W - 1 - x
    return y, x


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class MultiResSegDataset(MuViTDataset):
    """Multi-resolution crops for semantic segmentation.

    Each item is a dict with
        img   : float tensor (L, 3, S, S)
        bbox  : float tensor (L, 2, 2) world coordinates of every level
        label : long tensor (S, S) class map of the finest level
    """

    def __init__(
        self,
        records: Sequence[dict],
        levels: Sequence[int] = (1, 4, 8),
        crop_size: int = 128,
        crops_per_image: int = 8,
        train: bool = True,
        fg_prob: float = 0.3,
        random_nesting: bool = True,
        augment: bool = True,
        seed: int = 0,
        cache: bool = True,
        img_scale: float = 1.0,
        rle_order: str = "F",
        binary: bool = False,
        pad_value: int = 0,
    ):
        self.records = [r if isinstance(r, dict) else {"image": r[0], "mask": r[1], "class_id": 1} for r in records]
        self._levels = tuple(int(l) for l in levels)
        if list(self._levels) != sorted(self._levels):
            raise ValueError("levels must be in ascending order, e.g. (1, 4, 8)")
        self.crop = int(crop_size)
        self.crops_per_image = int(crops_per_image)
        self.train = train
        self.fg_prob = fg_prob
        self.random_nesting = random_nesting
        self.augment = augment and train
        self.seed = seed
        self.cache = cache
        self.img_scale = img_scale
        self.rle_order = rle_order
        self.binary = binary
        self.pad_value = pad_value
        self._min_size = self.crop * max(self._levels)
        self._cache: dict[int, tuple] = {}
        super().__init__()  # runs MuViT sanity check on sample 0

    @property
    def levels(self):
        return self._levels

    @property
    def n_channels(self):
        return 3

    @property
    def ndim(self):
        return 2

    def __len__(self):
        return len(self.records) * self.crops_per_image

    def get_image(self, i: int):
        if i in self._cache:
            return self._cache[i]
        rec = self.records[i]
        img, lab = load_cached(rec, self.img_scale, self.rle_order, self.binary)
        img = pad_to_min(img, self._min_size, self.pad_value)
        lab = pad_to_min(lab, self._min_size)
        fg = np.argwhere(lab > 0).astype(np.int32)
        if len(fg) > 20000:  # keep memory small
            fg = fg[np.random.default_rng(i).choice(len(fg), 20000, replace=False)]
        item = (img, lab, fg)
        if self.cache:
            self._cache[i] = item
        return item

    def preload(self, log_every: int = 50):
        """Load all images into RAM before DataLoader workers fork (memory is shared)."""
        if self.cache:
            for i in range(len(self.records)):
                self.get_image(i)
                if log_every and (i + 1) % log_every == 0:
                    print(f"  loaded {i + 1}/{len(self.records)} images", flush=True)
        return self

    def __getitem__(self, idx: int) -> dict:
        i = idx % len(self.records)
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed * 1_000_003 + idx)
        img, lab, fg = self.get_image(i)
        H, W = lab.shape

        # geometric augmentation on the whole image (views only) so that all levels and
        # the world coordinates stay consistent
        k, flip = 0, False
        if self.augment:
            k, flip = int(rng.integers(4)), bool(rng.integers(2))
            img, lab = np.rot90(img, k), np.rot90(lab, k)
            if flip:
                img, lab = img[:, ::-1], lab[:, ::-1]
        Ht, Wt = lab.shape

        S = self.crop
        if len(fg) and rng.random() < self.fg_prob:
            cy, cx = fg[rng.integers(len(fg))]
            cy, cx = _rot_flip_point(int(cy), int(cx), H, W, k, flip)
            cy += int(rng.integers(-S // 4, S // 4 + 1))
            cx += int(rng.integers(-S // 4, S // 4 + 1))
        else:
            cy, cx = int(rng.integers(Ht)), int(rng.integers(Wt))
        origin = (cy - S * self._levels[0] // 2, cx - S * self._levels[0] // 2)
        boxes = nested_boxes(Ht, Wt, S, self._levels, origin, rng=rng if self.random_nesting else None)
        x = extract_levels(img, boxes, S)
        y0, x0, s0 = boxes[0]
        y = np.ascontiguousarray(lab[y0:y0 + s0, x0:x0 + s0])
        if s0 != S:
            y = y[:: s0 // S, :: s0 // S]

        if self.augment:  # intensity augmentation, identical for all levels
            gain = rng.uniform(0.8, 1.2, size=(1, 3, 1, 1)) if rng.random() < 0.5 else rng.uniform(0.8, 1.2)
            bias = rng.uniform(-0.05, 0.05)
            x = np.clip(x * gain + bias, 0, 1)
            if rng.random() < 0.3:
                x = np.clip(x + rng.normal(0, 0.02, size=x.shape), 0, 1)

        return {
            "img": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "bbox": torch.from_numpy(boxes_to_bbox(boxes)),
            "label": torch.from_numpy(y.astype(np.int64)),
        }


FNCMultiResDataset = MultiResSegDataset  # backwards compatible name


# ----------------------------------------------------------------------------
# Tiles for full-image (sliding window) inference
# ----------------------------------------------------------------------------
def _starts(n, size, stride):
    if n <= size:
        return [0]
    s = list(range(0, n - size, stride))
    s.append(n - size)
    return s


def tile_origins(H, W, s0, overlap):
    stride = max(1, s0 - overlap)
    return [(y, x) for y in _starts(H, s0, stride) for x in _starts(W, s0, stride)]


def make_tile_batch(img, levels, crop, origins):
    xs, bbs, out_o = [], [], []
    H, W = img.shape[:2]
    for (y, x) in origins:
        boxes = nested_boxes(H, W, crop, levels, (y, x), rng=None)
        xs.append(extract_levels(img, boxes, crop))
        bbs.append(boxes_to_bbox(boxes))
        out_o.append((boxes[0][0], boxes[0][1]))
    return np.stack(xs), np.stack(bbs), out_o
