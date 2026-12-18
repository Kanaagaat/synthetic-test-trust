"""Build the three evaluation sets of the final project and save their ground-truth boxes.

    python final/sets.py

Sets (all paths are relative to the repository root):
    val        the real validation split of subset_v1 (202 images). Used only to choose the
               confidence threshold. Never used for training.
    test_own   my own test set: the real test split, but every glioma image is replaced by the
               synthetic twin I generated from it, with the boxes I drew blind (no model hints).
               51 twins + 151 real images (meningioma, pituitary, 45 without a tumor) = 202 images.
    test_real  the same 202 images, but with the real glioma images instead of the twins.
               Image i of test_own and image i of test_real differ only in where the glioma comes from.

    holdout    external real test (added 18.12.2026, after training): MRI slices from open-access case reports
               (PubMed Central, Wikimedia Commons), class from the source's diagnosis, boxes drawn by me
               (final/holdout/, final/holdout_build.py). Built only if final/holdout/sources.csv exists.

One real test glioma image has no accepted twin (its twin was rejected), so it is left out of both
tests; that is why they have 202 images, not 203.

Output: final/data/<set>.csv with one row per ground-truth box
        (image, cls, x1, y1, x2, y2 in 0..1 image coordinates) and one row with cls = -1 for an
        image without boxes, so that every image of the set is listed.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root
SUBSET = ROOT / "data" / "subset_v1"
OUT = ROOT / "final" / "data"


def read_yolo_label(path: Path):
    """YOLO label line: cls cx cy w h (normalized). Return a list of (cls, x1, y1, x2, y2)."""
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                c, cx, cy, w, h = line.split()
                cx, cy, w, h = float(cx), float(cy), float(w), float(h)
                boxes.append((int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def split_files(split):
    rows = csv.DictReader(open(SUBSET / "split_manifest.csv"))
    return sorted(r["file"] for r in rows if r["split"] == split)


def twins():
    """real test glioma file -> its labeled synthetic twin (generated/s_test/...jpg)."""
    out = {}
    for r in csv.DictReader(open(ROOT / "generated" / "manifest.csv")):
        if r["purpose"] == "s_test" and r["status"] == "labeled":
            out[r["refs"]] = ROOT / r["file"]
    return out


def build():
    sets = {"val": [], "test_own": [], "test_real": [], "holdout": []}

    # val: real images and the dataset's boxes
    for f in split_files("val"):
        sets["val"].append((SUBSET / "images" / "val" / f, SUBSET / "labels" / "val" / (Path(f).stem + ".txt")))

    # test_own and test_real, paired image by image
    tw = twins()
    for f in split_files("test"):
        img = SUBSET / "images" / "test" / f
        lab = SUBSET / "labels" / "test" / (Path(f).stem + ".txt")
        has_glioma = any(b[0] == 0 for b in read_yolo_label(lab))
        if has_glioma:
            if f not in tw:  # twin rejected -> drop the pair
                continue
            twin = tw[f]
            sets["test_own"].append((twin, twin.parent / "labels_blind" / (twin.stem + ".txt")))
        else:
            sets["test_own"].append((img, lab))
        sets["test_real"].append((img, lab))

    hold = ROOT / "final" / "holdout"
    if (hold / "sources.csv").exists():
        for r in csv.DictReader(open(hold / "sources.csv")):
            if r["in_test"] == "1":
                sets["holdout"].append((hold / "images" / f"{r['id']}.jpg", hold / "labels" / f"{r['id']}.txt"))
    else:
        del sets["holdout"]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, items in sets.items():
        n_boxes = 0
        with open(OUT / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "cls", "x1", "y1", "x2", "y2"])
            for img, lab in items:
                rel = img.relative_to(ROOT).as_posix()
                boxes = read_yolo_label(lab)
                n_boxes += len(boxes)
                if not boxes:
                    w.writerow([rel, -1, "", "", "", ""])
                for c, x1, y1, x2, y2 in boxes:
                    w.writerow([rel, c, f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}"])
        print(f"{name:10s} {len(items):4d} images  {n_boxes:4d} boxes  -> {OUT / (name + '.csv')}")


if __name__ == "__main__":
    build()
