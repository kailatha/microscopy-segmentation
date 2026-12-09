"""Train MuViT-seg (MuViT encoder + UNETR / ViT head) on a microscopy dataset.

Examples (HuBMAP + HPA, Kaggle hubmap-organ-segmentation)
--------
# MuViT[1,4,8] + UNETR, encoder initialised from the multi-resolution MAE
python train_seg.py --dataset hubmap --data_root /kaggle/input/hubmap-organ-segmentation \
    --splits runs/mae_148/splits.json --pretrained_mae runs/mae_148 --out runs/muvit_148_unetr_mae

# single-resolution ViT baseline MuViT[1] and the "naive bbox" ablation of the paper
python train_seg.py --dataset hubmap --data_root ... --levels 1 --out runs/muvit_1_unetr
python train_seg.py --dataset hubmap --data_root ... --naive_bbox --out runs/muvit_148_naive
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from muvit_micro.common import amp_dtype, get_device, get_splits, seed_everything
from muvit_micro.data import MultiResSegDataset
from muvit_micro.inference import collect_probs, evaluate_records, score_probs, selection_score, tune_postprocessing
from muvit_micro.metrics import seg_loss
from muvit_micro.model import MuViTSeg


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="hubmap", choices=["hubmap", "folder"])
    p.add_argument("--data_root", required=True)
    p.add_argument("--out", default="runs/muvit_seg")
    p.add_argument("--splits", default=None, help="existing splits.json (keep the same split as MAE pretraining)")
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--max_images", type=int, default=None, help="debug: use only N random images")
    p.add_argument("--binary", action="store_true", help="hubmap: one FTU class instead of one class per organ")
    p.add_argument("--img_scale", type=float, default=None, help="resize images on load (default 0.5 hubmap, 1.0 folder)")
    p.add_argument("--rle_order", default="F", choices=["F", "C"], help="RLE pixel order (HuBMAP = F, column-major)")
    p.add_argument("--pad_value", type=int, default=0)
    # multi-resolution input
    p.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--crop", type=int, default=128, help="pixels per level (S)")
    p.add_argument("--naive_bbox", action="store_true", help="ablation: no world-coordinate boxes")
    p.add_argument("--fixed_nesting", action="store_true", help="centre coarse crops instead of random nesting")
    p.add_argument("--fg_prob", type=float, default=0.3, help="probability of centring a crop on foreground")
    p.add_argument("--crops_per_image", type=int, default=8)
    p.add_argument("--val_crops_per_image", type=int, default=4)
    # model
    p.add_argument("--head", choices=["unetr", "vit"], default="unetr")
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--pretrained_mae", default=None, help="folder written by pretrain_mae.py")
    p.add_argument("--freeze_encoder", action="store_true")
    # optimisation
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--encoder_lr_mult", type=float, default=None, help="default 0.1 with --pretrained_mae, else 1")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--w_ce", type=float, default=1.0)
    p.add_argument("--w_dice", type=float, default=1.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--patience", type=int, default=30, help="early stopping on val score (0 = off)")
    # full-image evaluation
    p.add_argument("--overlap", type=int, default=0, help="tile overlap in px (0 = paper setting)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min_size", type=int, default=0, help="used only with --no_tune")
    p.add_argument("--val_full_every", type=int, default=5,
                   help="every N epochs score the FULL validation images (mDSC / Dice) and use it to pick best.pt (0 = crops only)")
    p.add_argument("--no_tune", action="store_true", help="do not tune threshold/min_size on val")
    p.add_argument("--tune_metric", default="dice", choices=["dice", "obj_f1", "mean"])
    p.add_argument("--skip_final_eval", action="store_true")
    a = p.parse_args(argv)
    if a.img_scale is None:
        a.img_scale = 0.5 if a.dataset == "hubmap" else 1.0
    return a


def build(args, num_classes):
    if args.pretrained_mae:
        return MuViTSeg.from_mae(args.pretrained_mae, levels=args.levels, head=args.head, naive_bbox=args.naive_bbox, num_classes=num_classes)
    return MuViTSeg(
        in_channels=3, levels=args.levels, num_classes=num_classes, patch_size=args.patch,
        dim=args.dim, heads=args.heads, num_layers=args.layers, head=args.head,
        dropout=args.dropout, naive_bbox=args.naive_bbox,
    )


@torch.no_grad()
def validate(model, loader, device, dtype, K):
    model.eval()
    tot, n = 0.0, 0
    cm = torch.zeros(K, K, dtype=torch.long)
    for batch in loader:
        x, b, y = batch["img"].to(device), batch["bbox"].to(device), batch["label"].to(device)
        with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
            logits = model(x, b)
        tot += seg_loss(logits, y).item() * len(x)
        n += len(x)
        pred = logits.argmax(1)
        cm += torch.bincount((y * K + pred).flatten().cpu(), minlength=K * K).reshape(K, K)
    cm = cm.double()
    tp = cm.diag()
    dice = 2 * tp / (2 * tp + cm.sum(0) - tp + cm.sum(1) - tp + 1e-9)
    present = cm.sum(1) > 0
    present[0] = False
    mdsc = dice[present].mean().item() if present.any() else 0.0
    return tot / max(n, 1), mdsc


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    dtype = None if args.no_amp else amp_dtype(device)
    print(f"device={device} amp={dtype}")

    splits, names = get_splits(args.dataset, args.data_root, out, args.splits, args.val_frac, args.test_frac, args.seed, args.max_images, args.binary)
    K = len(names)
    model = build(args, K).to(device)
    levels = model.levels
    dkw = dict(levels=levels, crop_size=args.crop, cache=not args.no_cache, random_nesting=not args.fixed_nesting,
               img_scale=args.img_scale, rle_order=args.rle_order, binary=args.binary, pad_value=args.pad_value, fg_prob=args.fg_prob)
    ekw = dict(img_scale=args.img_scale, rle_order=args.rle_order, binary=args.binary, pad_value=args.pad_value)
    train_ds = MultiResSegDataset(splits["train"], crops_per_image=args.crops_per_image, train=True, **dkw)
    val_ds = MultiResSegDataset(splits["val"], crops_per_image=args.val_crops_per_image, train=False, seed=args.seed, **dkw)
    if not args.no_cache:
        print("loading images into RAM ...")
        train_ds.preload()
        val_ds.preload()
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    enc_mult = args.encoder_lr_mult if args.encoder_lr_mult is not None else (0.1 if args.pretrained_mae else 1.0)
    if args.freeze_encoder:
        for p_ in model.encoder.parameters():
            p_.requires_grad = False
    groups = [{"params": list(model.head.parameters()), "lr": args.lr}]
    if not args.freeze_encoder:
        groups.append({"params": list(model.encoder.parameters()), "lr": args.lr * enc_mult})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    steps_per_epoch = max(len(train_dl), 1)
    total = args.epochs * steps_per_epoch
    warm = args.warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(warm, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    n_params = sum(p_.numel() for p_ in model.parameters()) / 1e6
    print(f"MuViT{list(levels)} + {args.head}: {n_params:.1f}M params, {K} classes")
    img0 = train_ds.get_image(0)[1].shape
    S0 = args.crop * levels[0]
    print(f"data: ALL {len(splits['train'])} train images are used every epoch, {args.crops_per_image} random crops each "
          f"= {len(train_ds)} crops/epoch, {steps_per_epoch} steps/epoch. Working image size ~{img0[0]}x{img0[1]}px "
          f"(img_scale={args.img_scale}). Level-1 crop {S0}x{S0}px, level-{levels[-1]} context "
          f"{args.crop * levels[-1]}x{args.crop * levels[-1]}px.")
    data_cfg = dict(dataset=args.dataset, class_names=names, img_scale=args.img_scale, crop=args.crop,
                    rle_order=args.rle_order, binary=args.binary, pad_value=args.pad_value)
    (out / "config.json").write_text(json.dumps(dict(vars(args), model_config=model.config, data_config=data_cfg), indent=1))

    hist_f = open(out / "history.csv", "w", newline="")
    hist = csv.writer(hist_f)
    hist.writerow(["epoch", "train_loss", "val_loss", "val_crop_score", "val_full_score", "lr", "time_s"])
    best, bad = -1.0, 0
    full = args.val_full_every > 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tl, nb = time.time(), 0.0, 0
        for batch in train_dl:
            x, b, y = batch["img"].to(device, non_blocking=True), batch["bbox"].to(device), batch["label"].to(device)
            with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype or torch.float32):
                logits = model(x, b)
            loss = seg_loss(logits, y, args.w_ce, args.w_dice)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
            nb += 1
        vl, vcrop = validate(model, val_dl, device, dtype, K)
        vfull = float("nan")
        if full and (epoch % args.val_full_every == 0 or epoch == args.epochs):
            pg = collect_probs(model, splits["val"], device, args.crop, args.overlap, args.batch, **ekw)
            vfull = selection_score(score_probs(pg, K, 0.5, 0, names), K)
            del pg
        lr_now = opt.param_groups[0]["lr"]
        dt = time.time() - t0
        sname = "mDSC" if K > 2 else "dice"
        msg = f"epoch {epoch:3d} | train {tl / max(nb, 1):.4f} | val {vl:.4f} | val crop {sname} {vcrop:.4f}"
        if not math.isnan(vfull):
            msg += f" | VAL FULL-IMAGE {sname} {vfull:.4f}"
        print(msg + f" | lr {lr_now:.2e} | {dt:.0f}s", flush=True)
        hist.writerow([epoch, tl / max(nb, 1), vl, vcrop, vfull, lr_now, round(dt, 1)])
        hist_f.flush()
        score = vfull if full else vcrop
        ck = {"config": model.config, "data_config": data_cfg, "state_dict": model.state_dict(), "epoch": epoch, "val_score": score}
        torch.save(ck, out / "last.pt")
        if math.isnan(score):
            continue
        if score > best:
            best, bad = score, 0
            torch.save(ck, out / "best.pt")
        else:
            bad += args.val_full_every if full else 1
            if args.patience and bad >= args.patience:
                print(f"early stopping (no improvement for {args.patience} epochs)")
                break
    hist_f.close()
    print(f"best val {'full-image' if full else 'crop'} score = {best:.4f}")

    if not args.skip_final_eval:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["state_dict"])
        results = {"class_names": names}
        thr, ms = args.threshold, args.min_size
        if not args.no_tune and splits["val"]:
            print("tuning threshold / min_size on the validation images ...")
            pg = collect_probs(model, splits["val"], device, args.crop, args.overlap, args.batch, **ekw)
            cfg_pp, table = tune_postprocessing(pg, K, metric=args.tune_metric, class_names=names)
            del pg
            thr, ms = cfg_pp["threshold"], cfg_pp["min_size"]
            results["postprocessing"] = cfg_pp
            (out / "postproc_grid.json").write_text(json.dumps(table, indent=1))
        for split in ("val", "test"):
            if not splits[split]:
                continue
            print(f"full-image evaluation on {split} ({len(splits[split])} images)")
            results[split] = evaluate_records(model, splits[split], device, args.crop, K, names, args.overlap, thr, ms,
                                              out_dir=out / f"eval_{split}", batch_size=args.batch, **ekw)
            print(split, json.dumps(results[split], indent=1))
        (out / "metrics.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
