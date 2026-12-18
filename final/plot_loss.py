"""Training and validation loss curves of the two main models (A_low baseline, C_low + synthetic).

    python final/plot_loss.py

Ultralytics writes one row per epoch to results.csv. The YOLO loss has three parts:
box (CIoU loss of the box), cls (binary cross-entropy of the class scores) and dfl (distribution
focal loss of the box edges). We plot their sum for train and for the real validation split.
Output: final/results/loss_curves.png
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"A_low": ROOT / "colab" / "runs_A", "C_low": ROOT / "colab" / "runs_BC"}
COLOR = {"A_low": "#1f77b4", "C_low": "#d62728"}


def curve(path, part):
    rows = list(csv.DictReader(open(path)))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    ep = [int(r["epoch"]) for r in rows]
    tot = [sum(float(r[f"{part}/{x}_loss"]) for x in ("box", "cls", "dfl")) for r in rows]
    return ep, tot


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, part, title in zip(axes, ("train", "val"), ("train loss", "validation loss (real val split)")):
    for regime, folder in RUNS.items():
        for seed in range(3):
            ep, tot = curve(folder / f"{regime}_s{seed}" / "results.csv", part)
            ax.plot(ep, tot, color=COLOR[regime], alpha=0.8, lw=1.2,
                    label=f"{regime} (3 seeds)" if seed == 0 else None)
    ax.axvline(90, color="gray", ls="--", lw=0.8)  # close_mosaic=10: mosaic augmentation off for the last 10 epochs
    ax.text(89, ax.get_ylim()[1] * 0.9, "mosaic off", ha="right", fontsize=8, color="gray")
    ax.set_yscale("log")  # early validation spikes (epochs 3-9) would otherwise hide the rest
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("box + cls + dfl loss")
axes[0].legend()
fig.suptitle("YOLO11n, 100 epochs: A_low (61 real gliomas) vs C_low (+182 synthetic)")
fig.tight_layout()
out = ROOT / "final" / "results" / "loss_curves.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print(out)
