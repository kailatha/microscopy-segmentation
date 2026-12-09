"""Helpers shared by the command line scripts."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import load_splits, save_splits, split_records
from .sources import get_records


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_splits(dataset, data_root, out_dir, splits_path=None, val_frac=0.15, test_frac=0.15, seed=42, max_images=None, binary=False):
    """Load an existing splits.json or create a new reproducible split (stratified per group/organ).

    Returns (splits, class_names). The split is saved to out_dir/splits.json.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if splits_path and Path(splits_path).exists():
        splits = load_splits(splits_path)
        meta = splits.pop("_meta", {})
        names = meta.get("class_names", ["background", "foreground"])
    else:
        records, names = get_records(dataset, data_root, binary)
        if max_images:
            rng = np.random.default_rng(seed)
            records = [records[i] for i in sorted(rng.choice(len(records), min(max_images, len(records)), replace=False))]
        splits = split_records(records, val_frac, test_frac, seed)
        meta = {"dataset": dataset, "class_names": names, "binary": binary}
    save_splits({**splits, "_meta": {**meta, "class_names": names}}, out_dir / "splits.json")
    counts = {k: len(v) for k, v in splits.items()}
    print(f"{counts} images per split, classes: {names}")
    groups = {}
    for r in splits["train"]:
        groups[r.get("group", "all")] = groups.get(r.get("group", "all"), 0) + 1
    if len(groups) > 1:
        print("train images per group:", groups)
    return splits, names


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device):
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16  # T4/P100 -> fp16


def resolve_postproc(ckpt, threshold, min_size):
    """Use the threshold/min_size tuned on val by train_seg.py (metrics.json) unless given explicitly."""
    tuned = {}
    m = Path(ckpt).parent / "metrics.json"
    if m.exists():
        tuned = json.loads(m.read_text()).get("postprocessing", {}) or {}
    t = threshold if threshold is not None else tuned.get("threshold", 0.5)
    ms = min_size if min_size is not None else tuned.get("min_size", 100)
    print(f"post-processing: threshold={t}, min_size={ms}" + (" (tuned on val)" if tuned else ""))
    return t, ms
