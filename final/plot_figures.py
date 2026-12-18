"""Figures for the report and slides.

    python final/plot_figures.py

fig_pairs.png  three real test gliomas (top) and the synthetic twins I generated from them (bottom), true boxes in green
fig_main.png   mAP@0.5 of every regime on my own test, the real test and the external web holdout (mean and std, 3 seeds)
"""
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "final" / "results"


def boxes_by_image(set_name):
    out, order = defaultdict(list), []
    for r in csv.DictReader(open(ROOT / "final" / "data" / f"{set_name}.csv")):
        if r["image"] not in order:
            order.append(r["image"])
        if int(r["cls"]) >= 0:
            out[r["image"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
    return out, order


def tile(path, boxes, size=300):
    im = cv2.imread(str(ROOT / path))
    h, w = im.shape[:2]
    for b in boxes:
        cv2.rectangle(im, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 210, 0), 3)
    return cv2.cvtColor(cv2.resize(im, (size, size)), cv2.COLOR_BGR2RGB)


# --- pairs
own, own_order = boxes_by_image("test_own")
real, real_order = boxes_by_image("test_real")
pairs = [(r, o) for r, o in zip(real_order, own_order) if r != o][:3]  # images that differ = glioma pairs
fig, ax = plt.subplots(2, 3, figsize=(7.5, 5.2))
for j, (r, o) in enumerate(pairs):
    ax[0, j].imshow(tile(r, real[r]))
    ax[1, j].imshow(tile(o, own[o]))
    ax[0, j].set_title(Path(r).name[:18], fontsize=7)
    ax[1, j].set_title(Path(o).name, fontsize=7)
for a in ax.ravel():
    a.axis("off")
ax[0, 0].text(-20, 150, "real test", rotation=90, va="center", ha="right", fontsize=10)
ax[1, 0].text(-20, 150, "my twin", rotation=90, va="center", ha="right", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig_pairs.png", dpi=150)

# --- main bar chart
rows = list(csv.DictReader(open(RES / "summary.csv")))
names = [r["regime"] for r in rows]
x = range(len(names))
series = [("test_own_mAP50", "own test (synthetic gliomas)", "#e8833a"), ("test_real_mAP50", "real test", "#2b6cb0")]
if "holdout_mAP50_mean" in rows[0]:
    series.append(("holdout_mAP50", "external web holdout (real)", "#5a5a5a"))
width = 0.8 / len(series)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for k, (col, label, color) in enumerate(series):
    m = [float(r[f"{col}_mean"]) for r in rows]
    s = [float(r[f"{col}_std"]) for r in rows]
    xs = [i + (k - (len(series) - 1) / 2) * width for i in x]
    ax.bar(xs, m, width * 0.95, yerr=s, capsize=2, color=color, label=label)
    for xi, mi, si in zip(xs, m, s):
        ax.text(xi, mi + si + 0.01, f"{mi:.2f}", ha="center", fontsize=6.5)
ax.set_xticks(list(x), names)
ax.set_ylim(0.3 if len(series) == 3 else 0.85, 1.08 if len(series) == 3 else 1.02)
ax.set_ylabel("mAP@0.5 (3 seeds)")
ax.axvspan(-0.5, 1.5, color="#f2f2f2", zorder=-1)
ax.text(0.5, 1.05 if len(series) == 3 else 1.008, "main comparison", ha="center", fontsize=8, color="#555")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(series), fontsize=8, frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(RES / "fig_main.png", dpi=150)
print(RES / "fig_pairs.png", RES / "fig_main.png")
