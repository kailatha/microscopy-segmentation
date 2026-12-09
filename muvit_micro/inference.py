"""Full-image tiled inference, evaluation and visualisation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import load_cached, make_tile_batch, pad_to_min, tile_origins
from .metrics import ObjectMeter, PixelMeter, probs_to_pred

PALETTE = np.array([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                    [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]], dtype=np.float32) / 255


def _window(S: int, overlap: int) -> np.ndarray:
    if overlap <= 0:
        return np.ones((S, S), np.float32)
    ramp = np.ones(S, np.float32)
    r = np.linspace(0.05, 1, overlap, dtype=np.float32)
    ramp[:overlap] = r
    ramp[-overlap:] = r[::-1]
    return np.outer(ramp, ramp)


@torch.no_grad()
def predict_image(model, img: np.ndarray, device, crop: int, overlap: int = 0, batch_size: int = 16, amp: bool = True, pad_value: int = 0) -> np.ndarray:
    """img (H, W, 3) uint8 at working resolution -> probability map (K, H, W) float32.

    overlap=0 reproduces the paper (tiled prediction without overlap); overlap > 0
    blends overlapping tiles with a smooth window.
    """
    model.eval()
    levels = model.levels
    H0, W0 = img.shape[:2]
    img = pad_to_min(img, crop * max(levels), pad_value)
    H, W = img.shape[:2]
    S = crop * levels[0]
    origins = tile_origins(H, W, S, overlap)
    win = _window(S, overlap)
    acc = None
    wsum = np.zeros((H, W), np.float32)
    use_amp = amp and device.type == "cuda"
    for i in range(0, len(origins), batch_size):
        xs, bbs, oo = make_tile_batch(img, levels, crop, origins[i:i + batch_size])
        x = torch.from_numpy(xs).to(device)
        b = torch.from_numpy(bbs).to(device)
        with torch.autocast(device.type, enabled=use_amp, dtype=torch.float16):
            logits = model(x, b)
        prob = logits.float().softmax(1).cpu().numpy()
        if acc is None:
            acc = np.zeros((prob.shape[1], H, W), np.float32)
        for p, (y0, x0) in zip(prob, oo):
            if p.shape[-1] != S:
                p = np.repeat(np.repeat(p, S // p.shape[-1], 1), S // p.shape[-1], 2)
            acc[:, y0:y0 + S, x0:x0 + S] += p * win
            wsum[y0:y0 + S, x0:x0 + S] += win
    acc /= np.maximum(wsum, 1e-6)[None]
    return acc[:, :H0, :W0]


def collect_probs(model, records, device, crop, overlap=0, batch_size=16, img_scale=1.0, rle_order="F", binary=False, pad_value=0):
    """Probability maps (uint8, 0..255) and GT class maps for a list of records."""
    out = []
    for rec in records:
        img, gt = load_cached(rec, img_scale, rle_order, binary)
        prob = predict_image(model, img, device, crop, overlap, batch_size, pad_value=pad_value)
        out.append(((prob * 255).round().astype(np.uint8), gt))
    return out


def score_probs(probs_gts, num_classes, threshold=0.5, min_size=0, class_names=None, objects=False):
    pix, obj = PixelMeter(num_classes, class_names), ObjectMeter(0.5)
    for prob, gt in probs_gts:
        pred = probs_to_pred(prob.astype(np.float32) / 255, threshold, min_size)
        pix.update(pred, gt)
        if objects:
            obj.update(pred, gt)
    res = pix.compute()
    if objects:
        res.update(obj.compute())
    return res


def selection_score(res: dict, num_classes: int) -> float:
    """Model selection metric: mDSC (mean Dice of foreground classes); = Dice for binary."""
    return res["mDSC"] if num_classes > 2 else res["dice"]


def tune_postprocessing(probs_gts, num_classes, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8), min_sizes=(0, 50, 100, 200, 400, 800), metric="dice", class_names=None, log=print):
    """Grid search of threshold and min object size on validation images.

    metric: "dice" (mDSC for multi-class, Dice for binary), "obj_f1" or "mean" of both.
    """
    best, best_cfg, table = -1, None, []
    for t in thresholds:
        for ms in min_sizes:
            r = score_probs(probs_gts, num_classes, t, ms, class_names, objects=metric != "dice")
            d = selection_score(r, num_classes)
            f = r.get("obj_f1@0.5", float("nan"))
            score = {"dice": d, "obj_f1": f, "mean": (d + f) / 2}[metric]
            table.append({"threshold": t, "min_size": ms, "score": d, "obj_f1": f})
            if score > best:
                best, best_cfg = score, {"threshold": t, "min_size": ms, "val_score": d}
    log(f"best post-processing on val ({metric}): {best_cfg}")
    return best_cfg, table


def evaluate_records(model, records, device, crop, num_classes, class_names=None, overlap=0, threshold=0.5, min_size=0,
                     out_dir=None, n_vis=6, batch_size=16, img_scale=1.0, rle_order="F", binary=False, pad_value=0, log=print):
    pix, obj = PixelMeter(num_classes, class_names), ObjectMeter(0.5)
    per_image = []
    for j, rec in enumerate(records):
        img, gt = load_cached(rec, img_scale, rle_order, binary)
        prob = predict_image(model, img, device, crop, overlap, batch_size, pad_value=pad_value)
        pred = probs_to_pred(prob, threshold, min_size)
        pix.update(pred, gt)
        obj.update(pred, gt)
        p, g = pred > 0, gt > 0
        d = p.sum() + g.sum()
        per_image.append({"image": Path(rec["image"]).name, "group": rec.get("group", ""),
                          "dice": 1.0 if d == 0 else float(2 * (p & g).sum() / d)})
        if out_dir is not None:
            out_dir = Path(out_dir)
            (out_dir / "pred_masks").mkdir(parents=True, exist_ok=True)
            from PIL import Image
            Image.fromarray(pred).save(out_dir / "pred_masks" / (Path(rec["image"]).stem + ".png"))
            if j < n_vis:
                save_overlay(img, gt, pred, out_dir / "vis" / (Path(rec["image"]).stem + ".png"), class_names)
        if (j + 1) % 10 == 0:
            log(f"  evaluated {j + 1}/{len(records)} images")
    res = pix.compute()
    res.update(obj.compute())
    groups = sorted({r["group"] for r in per_image})
    if len(groups) > 1:
        for g in groups:
            res[f"dice_per_image[{g}]"] = float(np.mean([r["dice"] for r in per_image if r["group"] == g]))
    if out_dir is not None:
        import json
        (Path(out_dir) / "per_image.json").write_text(json.dumps(per_image, indent=1))
    return res


def colorize(label: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(label, 0, len(PALETTE) - 1)]


def save_overlay(img, gt, pred, path, class_names=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 3 if gt is not None else 2
    fig, ax = plt.subplots(1, n, figsize=(6 * n, 6.4))
    base = img.astype(np.float32) / 255
    ax[0].imshow(img)
    ax[0].set_title("input")
    k = 1
    if gt is not None:
        ax[1].imshow(np.where(gt[..., None] > 0, 0.45 * base + 0.55 * colorize(gt), base))
        ax[1].set_title("ground truth")
        k = 2
    ax[k].imshow(np.where(pred[..., None] > 0, 0.45 * base + 0.55 * colorize(pred), base))
    ax[k].set_title("prediction")
    for a in ax:
        a.axis("off")
    if class_names and len(class_names) > 2:
        handles = [Patch(color=PALETTE[i], label=class_names[i]) for i in range(1, len(class_names))]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def show_sample(ds, idx: int = 0, path=None):
    """Plot the L levels of a multi-resolution sample (box of each finer level drawn in
    the next coarser one) and the level-1 label."""
    import matplotlib

    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from muvit.utils import box_annotate

    s = ds[idx]
    x = s["img"].numpy().copy()
    bbox = s["bbox"].numpy()
    if len(x) > 1:
        x = box_annotate(x, bbox, lines=False)
    L = len(x)
    fig, ax = plt.subplots(1, L + 1, figsize=(4 * (L + 1), 4))
    for i in range(L):
        ax[i].imshow(np.clip(x[i].transpose(1, 2, 0), 0, 1))
        (y0, x0), (y1, x1) = bbox[i]
        ax[i].set_title(f"level {ds.levels[i]}  y[{y0:.0f},{y1:.0f}) x[{x0:.0f},{x1:.0f})", fontsize=9)
        ax[i].axis("off")
    ax[L].imshow(colorize(s["label"].numpy()))
    ax[L].set_title("label (level 1)")
    ax[L].axis("off")
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=100)
        plt.close(fig)
    return fig
