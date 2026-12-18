"""List every error of one model at its validation threshold and draw them on one sheet.

    python final/errors.py --run C_low_s0 --set test_real
    python final/errors.py --run C_low_s0 --set test_own

Error types (IoU threshold 0.5, predictions with conf >= the threshold chosen on val):
    missed       a ground-truth box that no prediction of its class matched (false negative)
    wrong class  a prediction that overlaps a ground-truth box of ANOTHER class with IoU >= 0.5
    false box    any other unmatched prediction (false positive); "loose box" if it overlaps a
                 box of its own class with 0.1 <= IoU < 0.5 (right place, wrong size)
Helper columns for finding the cause: relative size of the box (share of the image area), the best
confidence of a same-class prediction below the threshold (for misses), whether the image is
synthetic. The cause itself is assigned by looking at the sheet (final/results/error_causes.csv).

Output: final/results/errors_<run>__<set>.csv and final/results/errors_<run>__<set>.jpg
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from metrics import NAMES, iou, load_gt, load_pred, match

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "final" / "results"


def threshold_of(run):
    for r in csv.DictReader(open(RES / "runs.csv")):
        if r["run"] == run:
            return float(r["conf_from_val"])
    raise SystemExit(f"{run} not in runs.csv")


def find_errors(run, set_name):
    t = threshold_of(run)
    gt = load_gt(set_name)
    preds = load_pred(ROOT / "final" / "predictions" / f"{run}__{set_name}.csv")
    matched = match(gt, preds)
    kept = [m for m in matched if m[0] >= t]
    errors = []

    # misses: ground-truth boxes not matched by a kept prediction of the same class
    for img, boxes in gt.items():
        for g_cls, g_box in boxes:
            hit = any(m[2] and m[3] == img and m[1] == g_cls and iou(m[4], g_box) >= 0.5 for m in kept)
            if not hit:
                below = [m[0] for m in matched if m[3] == img and m[1] == g_cls and m[0] < t and iou(m[4], g_box) >= 0.5]
                other = [(m[1], m[0]) for m in kept if m[3] == img and m[1] != g_cls and iou(m[4], g_box) >= 0.5]
                errors.append(dict(type="missed", image=img, cls=NAMES[g_cls], conf="", box=g_box,
                                   size=(g_box[2] - g_box[0]) * (g_box[3] - g_box[1]),
                                   best_conf_below_thr=round(max(below), 3) if below else "",
                                   note=f"predicted as {NAMES[other[0][0]]}" if other else ""))
    # unmatched kept predictions
    for conf, p_cls, tp, img, box, best_same in kept:
        if tp:
            continue
        other = [(g_cls, iou(box, g_box)) for g_cls, g_box in gt.get(img, []) if g_cls != p_cls]
        other = [o for o in other if o[1] >= 0.5]
        if other:
            kind, note = "wrong class", f"true class {NAMES[other[0][0]]}"
        elif best_same >= 0.1:
            kind, note = "false box", f"loose box (IoU {best_same:.2f} with a {NAMES[p_cls]} box)"
        else:
            kind, note = "false box", "no tumor box here" if not gt.get(img) else "tumor elsewhere in the image"
        errors.append(dict(type=kind, image=img, cls=NAMES[p_cls], conf=round(conf, 3), box=box,
                           size=(box[2] - box[0]) * (box[3] - box[1]), best_conf_below_thr="", note=note))
    for i, e in enumerate(errors, 1):
        e["id"] = f"{set_name}-{i:02d}"
        e["synthetic"] = "generated/" in e["image"]
    return errors, t, gt, kept


def draw_sheet(errors, gt, kept, out, tile=256, cols=6):
    tiles = []
    for e in errors:
        im = cv2.imread(str(ROOT / e["image"]))
        h, w = im.shape[:2]
        for g_cls, g in gt.get(e["image"], []):  # ground truth: green
            cv2.rectangle(im, (int(g[0] * w), int(g[1] * h)), (int(g[2] * w), int(g[3] * h)), (0, 200, 0), 2)
        for m in kept:  # kept predictions: red; the erroneous one thicker
            if m[3] == e["image"]:
                b = m[4]
                thick = 3 if (e["type"] != "missed" and np.allclose(b, e["box"])) else 1
                cv2.rectangle(im, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 0, 255), thick)
        im = cv2.resize(im, (tile, tile))
        cv2.rectangle(im, (0, 0), (tile, 34), (0, 0, 0), -1)
        cv2.putText(im, f"{e['id'][-2:]} {e['type']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(im, f"{e['cls']} {e['conf']}", (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 255), 1)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="C_low_s0")
    ap.add_argument("--set", default="test_real", choices=["test_own", "test_real", "holdout"])
    a = ap.parse_args()
    errors, t, gt, kept = find_errors(a.run, a.set)
    stem = RES / f"errors_{a.run}__{a.set}"
    with open(stem.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "type", "image", "synthetic", "cls", "conf", "box_share_of_image",
                    "best_conf_below_thr", "note", "x1", "y1", "x2", "y2"])
        for e in errors:
            w.writerow([e["id"], e["type"], e["image"], e["synthetic"], e["cls"], e["conf"], round(e["size"], 4),
                        e["best_conf_below_thr"], e["note"]] + [round(v, 4) for v in e["box"]])
    draw_sheet(errors, gt, kept, stem.with_suffix(".jpg"))
    from collections import Counter
    print(f"{a.run} on {a.set}, threshold {t}: {len(errors)} errors", dict(Counter(e["type"] for e in errors)))
    print(stem.with_suffix(".csv"))
