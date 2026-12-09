"""Losses and evaluation metrics (binary and multi-class)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from skimage import measure


# ----------------------------------------------------------------------------
# Loss: L = lambda_CE * CE + lambda_Dice * Dice (paper Eq. 5, both lambdas = 1)
# ----------------------------------------------------------------------------
def soft_dice_loss(logits, target, eps: float = 1.0, ignore_bg: bool = True):
    K = logits.shape[1]
    prob = logits.float().softmax(1)
    onehot = F.one_hot(target, K).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)  # batch dice (stable when crops contain no foreground)
    inter = (prob * onehot).sum(dims)
    denom = prob.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    if ignore_bg and K > 1:
        dice = dice[1:]
    return 1 - dice.mean()


def seg_loss(logits, target, w_ce: float = 1.0, w_dice: float = 1.0, class_weights=None):
    ce = F.cross_entropy(logits.float(), target, weight=class_weights)
    return w_ce * ce + w_dice * soft_dice_loss(logits, target)


# ----------------------------------------------------------------------------
# Post-processing
# ----------------------------------------------------------------------------
def postprocess(pred: np.ndarray, min_size: int = 20, fill_holes: bool = True) -> np.ndarray:
    """Binary mask: remove objects < min_size px and fill small holes."""
    pred = pred.astype(bool)
    if min_size > 0:
        lab = measure.label(pred)
        areas = np.bincount(lab.ravel())
        keep = areas >= min_size
        keep[0] = False
        pred = keep[lab]
    if fill_holes:
        lab = measure.label(~pred, connectivity=1)
        areas = np.bincount(lab.ravel())
        small = areas < 64
        small[0] = False
        pred = pred | small[lab]
    return pred


def probs_to_pred(prob: np.ndarray, threshold: float = 0.5, min_size: int = 0) -> np.ndarray:
    """prob (K, H, W) -> class map. Foreground where 1 - p(background) > threshold,
    class = most likely foreground class."""
    prob = prob.astype(np.float32)
    fg = (1.0 - prob[0]) > threshold
    if min_size > 0:
        fg = postprocess(fg, min_size)
    if prob.shape[0] == 2:
        return fg.astype(np.uint8)
    cls = prob[1:].argmax(0).astype(np.uint8) + 1
    return np.where(fg, cls, 0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Pixel metrics
# ----------------------------------------------------------------------------
class PixelMeter:
    """Confusion matrix over a dataset -> per-class Dice/IoU, mDSC, binary foreground metrics."""

    def __init__(self, num_classes: int = 2, class_names=None):
        self.K = num_classes
        self.names = class_names or [f"class{i}" for i in range(num_classes)]
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.per_image_dice = []
        self.organ_correct = []

    def update(self, pred: np.ndarray, gt: np.ndarray):
        pred = pred.astype(np.int64).ravel()
        gt = gt.astype(np.int64).ravel()
        self.cm += np.bincount(gt * self.K + pred, minlength=self.K ** 2).reshape(self.K, self.K)
        p, g = pred > 0, gt > 0
        tp, d = np.sum(p & g), p.sum() + g.sum()
        self.per_image_dice.append(1.0 if d == 0 else 2 * tp / d)
        if self.K > 2 and g.any():  # image-level class (organ) = majority predicted class
            gcls = np.bincount(gt[g]).argmax()
            pcls = np.bincount(pred[p], minlength=self.K)[1:].argmax() + 1 if p.any() else 0
            self.organ_correct.append(int(gcls == pcls))

    def compute(self) -> dict:
        cm = self.cm.astype(np.float64)
        e = 1e-9
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        dice = 2 * tp / (2 * tp + fp + fn + e)
        iou = tp / (tp + fp + fn + e)
        present = cm.sum(1) > 0
        # binary foreground (any class vs background)
        ftp = cm[1:, 1:].sum()
        ffp = cm[0, 1:].sum()
        ffn = cm[1:, 0].sum()
        res = {
            "dice": 2 * ftp / (2 * ftp + ffp + ffn + e),
            "iou": ftp / (ftp + ffp + ffn + e),
            "precision": ftp / (ftp + ffp + e),
            "recall": ftp / (ftp + ffn + e),
            "mDSC": float(dice[1:][present[1:]].mean()) if present[1:].any() else 0.0,
            "mDSC_with_bg": float(dice[present].mean()),
            "mIoU": float(iou[1:][present[1:]].mean()) if present[1:].any() else 0.0,
            "dice_per_image_mean": float(np.mean(self.per_image_dice)) if self.per_image_dice else 0.0,
        }
        if self.K > 2:
            for k in range(1, self.K):
                if present[k]:
                    res[f"dice[{self.names[k]}]"] = float(dice[k])
            if self.organ_correct:
                res["image_class_accuracy"] = float(np.mean(self.organ_correct))
        return res


# ----------------------------------------------------------------------------
# Object metrics: matching of connected components (foreground) by IoU
# ----------------------------------------------------------------------------
def match_objects(pred, gt, iou_thr: float = 0.5):
    lp = measure.label(pred > 0)
    lg = measure.label(gt > 0)
    n_p, n_g = lp.max(), lg.max()
    if n_p == 0 or n_g == 0:
        return 0, int(n_p), int(n_g), int(n_p), int(n_g)
    cont = np.bincount(lg.ravel().astype(np.int64) * (n_p + 1) + lp.ravel(), minlength=(n_g + 1) * (n_p + 1))
    cont = cont.reshape(n_g + 1, n_p + 1)
    area_g = cont.sum(1)[1:, None]
    area_p = cont.sum(0)[None, 1:]
    inter = cont[1:, 1:]
    iou = inter / (area_g + area_p - inter + 1e-9)
    r, c = linear_sum_assignment(-iou)
    tp = int((iou[r, c] >= iou_thr).sum())
    return tp, int(n_p - tp), int(n_g - tp), int(n_p), int(n_g)


class ObjectMeter:
    def __init__(self, iou_thr: float = 0.5):
        self.iou_thr = iou_thr
        self.tp = self.fp = self.fn = 0
        self.count_err = []

    def update(self, pred, gt):
        tp, fp, fn, n_p, n_g = match_objects(pred, gt, self.iou_thr)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.count_err.append(n_p - n_g)

    def compute(self) -> dict:
        e = 1e-9
        p = self.tp / (self.tp + self.fp + e)
        r = self.tp / (self.tp + self.fn + e)
        ce = np.array(self.count_err, dtype=float)
        return {
            f"obj_precision@{self.iou_thr}": p,
            f"obj_recall@{self.iou_thr}": r,
            f"obj_f1@{self.iou_thr}": 2 * p * r / (p + r + e),
            "count_mae": float(np.abs(ce).mean()) if len(ce) else 0.0,
            "count_bias": float(ce.mean()) if len(ce) else 0.0,
        }
