"""Unpack the radiologist's blind boxes (site export) into YOLO label files next to the images they belong to.

    python3 scripts/radiologist_labels.py radiologist/export_2026-12-04.json [--rater r1]

The rater saw 155 blind copies (radiologist/package/images/img_XXX.jpg: grayscale, padded to a square, 512 px);
radiologist/key/key.csv maps each copy to its source image. Boxes come back in the padded square's normalized
coordinates and are mapped back to the source image (undo the centered padding; the 512 resize is uniform).

Written (glioma = class 0; any non-glioma lines of the existing label are kept, the rater drew gliomas only):
    real test gliomas  -> generated/real_test_radiologist/labels_radiologist/<stem>.txt  (dataset label as base)
    OpenAI twins       -> generated/s_test/labels_radiologist/<stem>.txt                 (labels_blind as base)
    Gemini twins       -> generated/s_test_gemini/labels_radiologist/<stem>.txt
No file is written where the rater saw no tumor, so eval_tests.build_sets(real_labels="radiologist") drops that
pair, as the "blind" scenario does for the author's "can't see" cases. labels_radiologist/ stays out of the
public export (export_public.SKIP_DIRS) until the rater agrees to publish it.
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # synthetic_study/
DESK = ROOT.parent                                  # key.csv paths are relative to this folder
SUBSET_LABELS = DESK / "bonus_task" / "data" / "subset_v1" / "labels" / "test"
OUT = {"real": ROOT / "generated" / "real_test_radiologist" / "labels_radiologist",
       "openai": ROOT / "generated" / "s_test" / "labels_radiologist",
       "gemini": ROOT / "generated" / "s_test_gemini" / "labels_radiologist"}
BASE = {"real": lambda stem: SUBSET_LABELS / f"{stem}.txt",
        "openai": lambda stem: ROOT / "generated" / "s_test" / "labels_blind" / f"{stem}.txt",
        "gemini": lambda stem: ROOT / "generated" / "s_test_gemini" / "labels_blind" / f"{stem}.txt"}


def unpad(box, w, h):
    """[cx, cy, bw, bh] normalized to the centered square of side max(w, h) -> normalized to the w x h image."""
    side = max(w, h)
    cx, cy, bw, bh = box
    x0 = (cx - bw / 2) * side - (side - w) / 2
    x1 = (cx + bw / 2) * side - (side - w) / 2
    y0 = (cy - bh / 2) * side - (side - h) / 2
    y1 = (cy + bh / 2) * side - (side - h) / 2
    x0, x1 = max(0.0, x0), min(float(w), x1)
    y0, y1 = max(0.0, y0), min(float(h), y1)
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--rater", default="r1")
    args = ap.parse_args()
    ann = {a["id"]: a for a in json.load(open(args.export))["annotations"] if a["rater"] == args.rater}
    key = list(csv.DictReader(open(ROOT / "radiologist" / "key" / "key.csv")))
    if len(ann) != len(key):
        raise SystemExit(f"rater {args.rater} has {len(ann)} of {len(key)} images")
    for d in OUT.values():
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.txt"):
            old.unlink()
    n = {"written": 0, "not_visible": [], "boxes": 0, "kept_other_lines": 0}
    for r in key:
        a, src = ann[r["id"]], r["source"]
        img = DESK / r["file"]
        stem = img.stem
        if not a["visible"] or not a["boxes"]:
            n["not_visible"].append(f"{r['id']} {src} {stem}")
            continue
        w, h = Image.open(img).size
        other = [l for l in BASE[src](stem).read_text().splitlines() if l.strip() and l.split()[0] != "0"]
        n["kept_other_lines"] += len(other)
        lines = other + ["0 " + " ".join(f"{v:.6f}" for v in unpad(b, w, h)) for b in a["boxes"]]
        (OUT[src] / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n["written"] += 1
        n["boxes"] += len(a["boxes"])
    print(json.dumps(n, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
