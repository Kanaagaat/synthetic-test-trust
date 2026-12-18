"""Checks of the external web holdout before labeling: duplicates against all my data, and contact sheets.

    python final/holdout_check.py "<path to holdout_web>"

For every prepared image (crops/<class>/*.jpg) it computes
    MD5                exact copy of a dataset image?
    dHash (256 bits)   the same perceptual hash as the subset split (17x16 grayscale, LANCZOS); distance <= 28
                       bits = near-duplicate (the split's threshold), 29-40 = look at it by eye
and compares with all 1,350 real images of data/subset_v1 (train, val, test), all generated images, and the
other holdout images. Writes <holdout>/dup_check.csv and <holdout>/sheets/<class>.jpg (numbered tiles).
"""
import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NEAR, LOOK = 28, 40


def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16), Image.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main(hold):
    hold = Path(hold)
    rows = list(csv.DictReader(open(hold / "sources.csv", encoding="utf-8-sig")))
    ref = sorted((ROOT / "data" / "subset_v1" / "images").rglob("*.jpg")) + sorted((ROOT / "generated").rglob("*.jpg"))
    ref = [p for p in ref if "/raw/" not in p.as_posix() and "sheet" not in p.name and "drafts" not in p.name]
    ref_md5 = {md5(p): p for p in ref}
    ref_h = np.stack([dhash(p) for p in ref])
    hold_h = {r["id"]: dhash(hold / r["crop_file"]) for r in rows}
    out = []
    for r in rows:
        h = hold_h[r["id"]]
        d = (ref_h != h).sum(1)
        j = int(d.argmin())
        others = [((hold_h[k] != h).sum(), k) for k in hold_h if k != r["id"]]
        dmin_h, k_h = min(others)
        m = md5(hold / r["crop_file"])
        flag = "EXACT COPY" if m in ref_md5 else ("near-duplicate" if d[j] <= NEAR else ("look" if d[j] <= LOOK else ""))
        if not flag and dmin_h <= NEAR and r["case_id"] != next(x["case_id"] for x in rows if x["id"] == k_h):
            flag = "holdout near-duplicate of another case"
        out.append(dict(id=r["id"], cls=r["class"], nearest_dataset=ref[j].relative_to(ROOT).as_posix(),
                        dhash_dist=int(d[j]), nearest_holdout=k_h, holdout_dist=int(dmin_h), flag=flag))
    with open(hold / "dup_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} holdout images vs {len(ref)} dataset/generated images")
    print("min dHash distance to my data:", min(o["dhash_dist"] for o in out))
    for o in out:
        if o["flag"]:
            print(o)

    # contact sheets
    (hold / "sheets").mkdir(exist_ok=True)
    for cls in sorted({r["class"] for r in rows}):
        tiles = []
        for r in [x for x in rows if x["class"] == cls]:
            im = cv2.imread(str(hold / r["crop_file"]))
            im = cv2.resize(im, (240, 240))
            cv2.rectangle(im, (0, 0), (240, 22), (0, 0, 0), -1)
            cv2.putText(im, f"{r['id']} {r['plane'][:3]} {r['sequence'][:6]}", (3, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 6:
            tiles.append(np.zeros((240, 240, 3), np.uint8))
        sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(hold / "sheets" / f"{cls}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(sys.argv[1])
