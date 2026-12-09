"""Evaluate a trained MuViT-seg checkpoint on full images (tiled inference).

python evaluate.py --ckpt runs/muvit_148_unetr_mae/best.pt --splits runs/muvit_148_unetr_mae/splits.json --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from muvit_micro.common import get_device, resolve_postproc
from muvit_micro.data import load_splits
from muvit_micro.inference import evaluate_records
from muvit_micro.model import load_checkpoint


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--threshold", type=float, default=None, help="default: value tuned on val")
    p.add_argument("--min_size", type=int, default=None, help="default: value tuned on val")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    device = get_device()
    model = load_checkpoint(args.ckpt, device)
    dc = torch.load(args.ckpt, map_location="cpu", weights_only=False).get("data_config", {})
    thr, ms = resolve_postproc(args.ckpt, args.threshold, args.min_size)
    records = load_splits(args.splits)[args.split]
    names = dc.get("class_names", ["background", "foreground"])
    out = Path(args.out or Path(args.ckpt).parent / f"eval_{args.split}_ov{args.overlap}")
    res = evaluate_records(model, records, device, dc.get("crop", 128), len(names), names, args.overlap, thr, ms,
                           out_dir=out, batch_size=args.batch, img_scale=dc.get("img_scale", 1.0),
                           rle_order=dc.get("rle_order", "F"), binary=dc.get("binary", False), pad_value=dc.get("pad_value", 0))
    print(json.dumps(res, indent=1))
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
