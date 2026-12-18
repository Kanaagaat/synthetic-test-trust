# External real holdout (web, hand-labeled)

A second, fully real test set, added on 18 December 2026 **after** the models were trained (November 2026).
It was committed before its single evaluation and was never used for any training or selection choice.

- **Source**: MRI figures of open-access case reports and articles (PubMed Central Open Access; 2 images from
  Wikimedia Commons), collected with a browser agent (OpenAI Codex) under fixed rules: open licenses only,
  robots.txt and site terms respected, no Kaggle / Figshare / Br35H / SARTAJ / BraTS images or mirrors, one
  panel per figure, no arrows or text on the brain, at most 2 slices per patient. Every image: page URL,
  image URL, license, authors and the caption's diagnosis in `sources.csv`; the file as downloaded in `raw/`.
- **Class** = the diagnosis written by the authors (glioma incl. glioblastoma and astrocytoma; meningioma;
  pituitary adenoma; no tumor = described as normal). I did not diagnose anything.
- **Boxes**: drawn by me in `final/label_holdout.py`, without any model hint, with the same rules as my
  synthetic twins (one box per tumor, whole tumor with its enhancing rim and cystic or necrotic center, not
  the edema). Tumor images where I could not find the tumor were left out (`in_test = 0`); no_tumor images
  were confirmed with the button "tumor not visible" and have empty label files.
- **No overlap with my data**: `final/holdout_check.py` compared every image with all 1,350 real and all
  generated images: no exact copy, smallest dHash distance 45 of 256 bits (near-duplicate threshold 28).

**In the test: 118 images, 73 boxes** (left out: 22).

| class | images | axial | coronal | sagittal |
|---|---:|---:|---:|---:|
| glioma | 26 | 22 | 4 | 0 |
| meningioma | 22 | 13 | 6 | 3 |
| pituitary | 25 | 13 | 8 | 4 |
| no_tumor | 45 | 25 | 10 | 10 |

Licenses: CC BY 4.0 (78), CC BY 3.0 (16), CC BY-NC 4.0 (13), CC BY-NC 3.0 (5), CC BY 2.0 (3), CC BY-SA 3.0 (1), CC BY-SA 4.0 (1), CC BY 2.5 (1).
Images are reused under these licenses with attribution to the authors listed per image in `sources.csv`;
they are not my work. Not for clinical use.

Limitations: many slices are T2 or FLAIR, while the training tumors are mostly contrast T1; the figures
were chosen by the authors to show clear cases; one annotator without radiology training.
