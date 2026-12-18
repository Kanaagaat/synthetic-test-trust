"""Compute detection metrics from saved files only: ground-truth boxes + predicted boxes with scores.
No model is loaded, so every reported number can be recomputed in a second.

    python final/metrics.py --set test_own --pred final/predictions/C_low_s0__test_own.csv
    python final/metrics.py --set test_own --pred final/predictions/C_low_s0__test_own.csv --conf 0.30

Matching (the usual VOC/COCO rule, IoU threshold 0.5):
    For one class, sort all its predictions over the whole set by confidence, highest first.
    Each prediction takes the unmatched ground-truth box of the same class in the same image with
    the highest IoU. If that IoU >= 0.5 the prediction is a true positive (TP) and the box is now
    matched; otherwise it is a false positive (FP). Ground-truth boxes never matched are misses (FN).

AP50 of a class: area under its precision-recall curve, made monotone (precision at recall r =
best precision at any recall >= r) and sampled at 101 recall points 0, 0.01, ..., 1
(the same interpolation as ultralytics and COCO).
mAP@0.5: the mean of AP50 over the classes that have ground-truth boxes in the set.

Precision and recall at a confidence threshold t: keep predictions with conf >= t, then
    precision = TP / (TP + FP),  recall = TP / (number of ground-truth boxes), over all classes.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "Glioma", 1: "Meningioma", 2: "Pituitary"}
IOU_THR = 0.5


def load_gt(set_name):
    """image -> list of [cls, box(4), matched_flag]."""
    gt = defaultdict(list)
    for r in csv.DictReader(open(ROOT / "final" / "data" / f"{set_name}.csv")):
        if int(r["cls"]) >= 0:
            gt[r["image"]].append([int(r["cls"]), np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")])])
    return gt


def load_pred(path):
    """list of (image, cls, conf, box)."""
    return [(r["image"], int(r["cls"]), float(r["conf"]), np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
            for r in csv.DictReader(open(path))]


def iou(a, b):
    """Intersection over union of two boxes x1, y1, x2, y2."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, preds):
    """Greedy matching by confidence, separately per class.
    Returns a list of (conf, cls, is_tp, image, box, best_iou) sorted by confidence, highest first."""
    used = {img: [False] * len(boxes) for img, boxes in gt.items()}
    out = []
    for p_img, p_cls, p_conf, p_box in sorted(preds, key=lambda p: -p[2]):
        best, best_j = 0.0, -1
        for j, (g_cls, g_box) in enumerate(gt.get(p_img, [])):
            if g_cls == p_cls and not used[p_img][j]:
                v = iou(p_box, g_box)
                if v > best:
                    best, best_j = v, j
        tp = best >= IOU_THR
        if tp:
            used[p_img][best_j] = True
        out.append((p_conf, p_cls, tp, p_img, p_box, best))
    return out


def ap101(tp_flags, n_gt):
    """101-point interpolated average precision from TP flags sorted by confidence."""
    if n_gt == 0:
        return float("nan")
    tp = np.cumsum(tp_flags)
    fp = np.cumsum(~np.asarray(tp_flags, dtype=bool))
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))  # monotone envelope
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def evaluate(set_name, pred_path, conf=None):
    gt = load_gt(set_name)
    matched = match(gt, load_pred(pred_path))
    n_gt = defaultdict(int)
    for boxes in gt.values():
        for c, _ in boxes:
            n_gt[c] += 1
    res = {"set": set_name, "pred": str(pred_path), "n_images": len(set(r["image"] for r in csv.DictReader(
        open(ROOT / "final" / "data" / f"{set_name}.csv")))), "n_gt": {NAMES[c]: n for c, n in sorted(n_gt.items())}}
    ap = {}
    for c in sorted(n_gt):
        flags = [m[2] for m in matched if m[1] == c]
        ap[NAMES[c]] = ap101(flags, n_gt[c])
    res["AP50"] = ap
    res["mAP50"] = float(np.mean(list(ap.values())))
    if conf is not None:
        kept = [m for m in matched if m[0] >= conf]
        tp = int(sum(m[2] for m in kept))
        res["conf"] = conf
        res["precision"] = tp / max(len(kept), 1)
        res["recall"] = tp / sum(n_gt.values())
        res["TP"], res["FP"], res["FN"] = tp, len(kept) - tp, sum(n_gt.values()) - tp
    return res


def choose_threshold(pred_path_val):
    """Confidence threshold with the highest F1 on val (grid 0.01 ... 0.99), all classes together."""
    gt = load_gt("val")
    matched = match(gt, load_pred(pred_path_val))
    n_gt = sum(len(b) for b in gt.values())
    best = (-1.0, None)
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        kept = [m for m in matched if m[0] >= t]
        tp = int(sum(m[2] for m in kept))
        p, r = tp / max(len(kept), 1), tp / n_gt
        f1 = 2 * p * r / max(p + r, 1e-9)
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1], best[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["val", "test_own", "test_real", "holdout"])
    ap.add_argument("--pred", required=True, help="final/predictions/<name>__<set>.csv")
    ap.add_argument("--conf", type=float, default=None, help="threshold for precision/recall")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.set, a.pred, a.conf), indent=1))
