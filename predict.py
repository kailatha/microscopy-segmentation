"""Segment new images (a folder or a single file).

python predict.py --ckpt runs/muvit_148_unetr_mae/best.pt --input path/to/images --out predictions
Writes <name>_mask.png (class map, 0 = background), <name>_overlay.png and summary.csv
(number of objects, foreground area and the majority predicted class per image).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage import measure

from muvit_micro.common import get_device, resolve_postproc
from muvit_micro.data import IMG_EXTS, load_image
from muvit_micro.inference import predict_image, save_overlay
from muvit_micro.metrics import probs_to_pred
from muvit_micro.model import load_checkpoint


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="predictions")
    p.add_argument("--overlap", type=int, default=32)
    p.add_argument("--threshold", type=float, default=None, help="default: value tuned on val")
    p.add_argument("--min_size", type=int, default=None, help="default: value tuned on val")
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args(argv)

    device = get_device()
    model = load_checkpoint(args.ckpt, device)
    dc = torch.load(args.ckpt, map_location="cpu", weights_only=False).get("data_config", {})
    names = dc.get("class_names", ["background", "foreground"])
    thr, ms = resolve_postproc(args.ckpt, args.threshold, args.min_size)
    inp = Path(args.input)
    files = [inp] if inp.is_file() else sorted(f for f in inp.rglob("*") if f.suffix.lower() in IMG_EXTS and "mask" not in str(f).lower())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "n_objects", "foreground_px", "majority_class"])
        for f in files:
            img = load_image(str(f), dc.get("img_scale", 1.0))
            prob = predict_image(model, img, device, dc.get("crop", 128), args.overlap, args.batch, pad_value=dc.get("pad_value", 0))
            pred = probs_to_pred(prob, thr, ms)
            n = int(measure.label(pred > 0).max())
            maj = names[int(np.bincount(pred[pred > 0], minlength=len(names))[1:].argmax()) + 1] if (pred > 0).any() else "-"
            Image.fromarray(pred).save(out / f"{f.stem}_mask.png")
            save_overlay(img, None, pred, out / f"{f.stem}_overlay.png", names)
            w.writerow([f.name, n, int((pred > 0).sum()), maj])
            print(f"{f.name}: {n} objects, majority class {maj}")


if __name__ == "__main__":
    main()
