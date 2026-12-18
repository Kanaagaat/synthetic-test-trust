"""Run one trained detector on one evaluation set and save every predicted box.

    python final/predict.py --weights final/weights/C_low_s0.pt --set test_own --name C_low_s0

Settings are the ones used in validation: image size 512, confidence >= 0.001 (keep almost all
boxes, so that AP can be computed over the whole precision-recall curve), NMS IoU 0.7, at most
300 boxes per image. The confidence threshold for precision and recall is chosen later on val.

Output: final/predictions/<name>__<set>.csv
        image, cls, conf, x1, y1, x2, y2   (box corners in 0..1 image coordinates)
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "final" / "predictions"


def images_of(set_name):
    """The images of a set, in the order of final/data/<set>.csv."""
    seen = []
    for r in csv.DictReader(open(ROOT / "final" / "data" / f"{set_name}.csv")):
        if r["image"] not in seen:
            seen.append(r["image"])
    return seen


def predict(weights, set_name, name, device="cpu"):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    images = images_of(set_name)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = PRED_DIR / f"{name}__{set_name}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "cls", "conf", "x1", "y1", "x2", "y2"])
        for i in range(0, len(images), 32):
            batch = images[i:i + 32]
            results = model.predict([str(ROOT / p) for p in batch], imgsz=512, conf=0.001, iou=0.7,
                                    max_det=300, device=device, verbose=False)
            for rel, res in zip(batch, results):
                b = res.boxes
                for c, s, xyxy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist()):
                    w.writerow([rel, int(c), f"{s:.5f}"] + [f"{v:.6f}" for v in xyxy])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--set", required=True, choices=["val", "test_own", "test_real", "holdout"])
    ap.add_argument("--name", required=True, help="run name, e.g. C_low_s0")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    print(predict(a.weights, a.set, a.name, a.device))
