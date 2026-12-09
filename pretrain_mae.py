"""Multi-resolution MAE pre-training of the MuViT encoder (paper Sec. 3.3).

Uses the official `MuViTMAE2d` (Dirichlet-weighted masking across levels,
masking ratio 0.75, one lightweight 2-layer decoder per level, MSE loss) on
nested multi-resolution crops of the training images (no labels are used).

Example
-------
python pretrain_mae.py --data_root /kaggle/input/fluorescent-neuronal-cells --out runs/mae_148 --epochs 200
The encoder is saved in runs/mae_148 (config.yaml + model.pth) and the split in
runs/mae_148/splits.json; pass both to train_seg.py (--pretrained_mae, --splits).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from muvit_micro.common import get_splits, seed_everything
from muvit_micro.compat import MuViTMAE2d
from muvit_micro.data import MultiResSegDataset


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="hubmap", choices=["hubmap", "folder"])
    p.add_argument("--data_root", required=True)
    p.add_argument("--img_scale", type=float, default=None, help="default 0.5 hubmap, 1.0 folder")
    p.add_argument("--rle_order", default="F", choices=["F", "C"])
    p.add_argument("--out", default="runs/mae")
    p.add_argument("--splits", default=None)
    p.add_argument("--use_splits", nargs="+", default=["train"], help="which splits to pretrain on (unlabeled)")
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--dec_layers", type=int, default=2)
    p.add_argument("--dec_dim", type=int, default=256)
    p.add_argument("--masking_ratio", type=float, default=0.75)
    p.add_argument("--masking_mode", default="dirichlet", choices=["dirichlet", "random"])
    p.add_argument("--crops_per_image", type=int, default=16)
    p.add_argument("--fg_prob", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-4 * sqrt(batch/128) as in muvit")
    p.add_argument("--precision", default=None, help="bf16-mixed / 16-mixed / 32 (auto)")
    p.add_argument("--logger", default="tensorboard", choices=["tensorboard", "wandb", "none"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None, help="lightning ckpt to resume from")
    a = p.parse_args(argv)
    if a.img_scale is None:
        a.img_scale = 0.5 if a.dataset == "hubmap" else 1.0
    return a


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    out = Path(args.out)
    splits, _ = get_splits(args.dataset, args.data_root, out, args.splits, seed=args.seed, max_images=args.max_images)
    recs = [p for s in args.use_splits for p in splits[s]]
    val_recs = splits["val"] or recs[:2]

    common = dict(levels=args.levels, crop_size=args.crop, fg_prob=args.fg_prob, img_scale=args.img_scale, rle_order=args.rle_order)
    train_ds = MultiResSegDataset(recs, crops_per_image=args.crops_per_image, train=True, **common)
    val_ds = MultiResSegDataset(val_recs, crops_per_image=2, train=False, seed=args.seed, **common)
    train_ds.preload()
    val_ds.preload()
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = MuViTMAE2d(
        in_channels=3, levels=tuple(args.levels), patch_size=args.patch,
        num_layers=args.layers, dim=args.dim, heads=args.heads,
        num_layers_decoder=args.dec_layers, dim_decoder=args.dec_dim,
        masking_ratio=args.masking_ratio, masking_mode=args.masking_mode,
    )
    print(f"MAE params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, {len(train_ds)} crops/epoch")

    precision = args.precision
    if precision is None:
        if torch.cuda.is_available():
            precision = "bf16-mixed" if torch.cuda.get_device_capability()[0] >= 8 else "16-mixed"
        else:
            precision = "32"
    logger = None if args.logger == "none" else args.logger
    if logger == "tensorboard":
        try:
            import tensorboard  # noqa: F401
        except ImportError:
            try:
                import tensorboardX  # noqa: F401
            except ImportError:
                print("tensorboard not installed -> training without logger")
                logger = None
    model.fit(
        train_dl, val_dl, output=out, num_epochs=args.epochs, lr=args.lr,
        warmup_epochs=args.warmup_epochs, precision=precision,
        logger=logger,
        wandb_project="muvit-fnc", ckpt_path=args.resume,
    )
    print(f"MAE saved to {out} (use --pretrained_mae {out} in train_seg.py)")


if __name__ == "__main__":
    main()
