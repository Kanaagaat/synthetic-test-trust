"""Copy the hand-labeled external web holdout into the repository (final/holdout/).

    python final/holdout_build.py "<path to holdout_web>"

What goes in the test (in_test = 1):
    glioma / meningioma / pituitary  saved with at least one box drawn by me
    no_tumor                         confirmed by me as "no tumor visible" (no boxes)
What stays out (in_test = 0): tumor images where I could not see the tumor (the source says there is one).
Output: final/holdout/images/<id>.jpg, labels/<id>.txt (YOLO; empty = no tumor), raw/<id>_orig.* (the file as
downloaded), sources.csv (all 140 candidates with source, license, author and my decision), review_log.csv.
"""
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final" / "holdout"
HOLD = Path(sys.argv[1]).resolve()

rows = list(csv.DictReader(open(HOLD / "sources.csv", encoding="utf-8-sig")))
last = {}
for r in csv.DictReader(open(HOLD / "review_log.csv")):
    last[r["id"]] = r

if OUT.exists():
    shutil.rmtree(OUT)
for d in ("images", "labels", "raw"):
    (OUT / d).mkdir(parents=True)

out_rows, n = [], {"in": 0, "out": 0}
for r in rows:
    d = last[r["id"]]
    lab = HOLD / "labels" / f"{r['id']}.txt"
    if r["class"] == "no_tumor":
        in_test = d["decision"] == "save" or d["reason"] == "tumor not visible"
        decision = "no tumor visible (confirmed)"
    else:
        in_test = d["decision"] == "save" and lab.exists() and lab.read_text().strip() != ""
        decision = f"{d['n_boxes']} box(es)" if in_test else f"rejected: {d['reason']}"
    if in_test:
        shutil.copy(HOLD / r["crop_file"], OUT / "images" / f"{r['id']}.jpg")
        (OUT / "labels" / f"{r['id']}.txt").write_text(lab.read_text() if lab.exists() and r["class"] != "no_tumor" else "")
        orig = HOLD / r["orig_file"]
        shutil.copy(orig, OUT / "raw" / orig.name)
    n["in" if in_test else "out"] += 1
    out_rows.append({"id": r["id"], "class": r["class"], "in_test": int(in_test), "my_decision": decision,
                     "plane": r["plane"], "sequence": r["sequence"], "source_site": r["source_site"],
                     "page_url": r["page_url"], "image_url": r["image_url"], "title_or_figure": r["title_or_figure"],
                     "diagnosis_text": r["diagnosis_text"], "license": r["license"], "author": r["author"],
                     "case_id": r["case_id"], "downloaded_at": r["downloaded_at"], "notes": r["notes"]})

with open(OUT / "sources.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
shutil.copy(HOLD / "review_log.csv", OUT / "review_log.csv")
print(f"in test: {n['in']}, left out: {n['out']} -> {OUT}")

# README of the holdout folder (counts are computed, the text is fixed)
from collections import Counter  # noqa: E402

tin = [r for r in out_rows if r["in_test"] == 1]
cls_n = Counter(r["class"] for r in tin)
plane_n = Counter((r["class"], r["plane"]) for r in tin)
lic_n = Counter(r["license"] for r in tin)
n_boxes = sum(len([l for l in (OUT / "labels" / f"{r['id']}.txt").read_text().splitlines() if l.strip()]) for r in tin)
lines = [
    "# External real holdout (web, hand-labeled)",
    "",
    "A second, fully real test set, added on 18 December 2026 **after** the models were trained (November 2026).",
    "It was committed before its single evaluation and was never used for any training or selection choice.",
    "",
    "- **Source**: MRI figures of open-access case reports and articles (PubMed Central Open Access; 2 images from",
    "  Wikimedia Commons), collected with a browser agent (OpenAI Codex) under fixed rules: open licenses only,",
    "  robots.txt and site terms respected, no Kaggle / Figshare / Br35H / SARTAJ / BraTS images or mirrors, one",
    "  panel per figure, no arrows or text on the brain, at most 2 slices per patient. Every image: page URL,",
    "  image URL, license, authors and the caption's diagnosis in `sources.csv`; the file as downloaded in `raw/`.",
    "- **Class** = the diagnosis written by the authors (glioma incl. glioblastoma and astrocytoma; meningioma;",
    "  pituitary adenoma; no tumor = described as normal). I did not diagnose anything.",
    "- **Boxes**: drawn by me in `final/label_holdout.py`, without any model hint, with the same rules as my",
    "  synthetic twins (one box per tumor, whole tumor with its enhancing rim and cystic or necrotic center, not",
    "  the edema). Tumor images where I could not find the tumor were left out (`in_test = 0`); no_tumor images",
    "  were confirmed with the button \"tumor not visible\" and have empty label files.",
    "- **No overlap with my data**: `final/holdout_check.py` compared every image with all 1,350 real and all",
    "  generated images: no exact copy, smallest dHash distance 45 of 256 bits (near-duplicate threshold 28).",
    "",
    f"**In the test: {len(tin)} images, {n_boxes} boxes** (left out: {len(out_rows) - len(tin)}).",
    "",
    "| class | images | axial | coronal | sagittal |",
    "|---|---:|---:|---:|---:|",
]
for c in ("glioma", "meningioma", "pituitary", "no_tumor"):
    lines.append(f"| {c} | {cls_n[c]} | {plane_n[(c, 'axial')]} | {plane_n[(c, 'coronal')]} | {plane_n[(c, 'sagittal')]} |")
lines += ["", "Licenses: " + ", ".join(f"{k} ({v})" for k, v in lic_n.most_common()) + ".",
          "Images are reused under these licenses with attribution to the authors listed per image in `sources.csv`;",
          "they are not my work. Not for clinical use.", "",
          "Limitations: many slices are T2 or FLAIR, while the training tumors are mostly contrast T1; the figures",
          "were chosen by the authors to show clear cases; one annotator without radiology training."]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
