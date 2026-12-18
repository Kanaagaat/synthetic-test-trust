"""Group the errors of one model on the external holdout by rule (no hand assignment here).

    python final/errors.py --run C_low_s0 --set holdout      # first: list the errors
    python final/holdout_causes.py --run C_low_s0

Rules, checked in this order for a missed box: a kept box of another class covers it -> "found but wrong class";
the slice is T2 or FLAIR -> "T2/FLAIR slice" (training tumors are mostly contrast T1); a box of the right class
exists below the threshold -> "found below the threshold"; otherwise "not found at all".
Output: final/results/holdout_causes_<run>.csv and the counts on screen.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "final" / "results"

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="C_low_s0")
a = ap.parse_args()
src = {f"final/holdout/images/{r['id']}.jpg": r for r in csv.DictReader(open(ROOT / "final" / "holdout" / "sources.csv"))}
rows = list(csv.DictReader(open(RES / f"errors_{a.run}__holdout.csv")))
out = []
for r in rows:
    seq = src[r["image"]]["sequence"].lower()
    if r["type"] == "missed":
        if r["note"].startswith("predicted as"):
            cause = "missed: found but wrong class"
        elif "t2" in seq or "flair" in seq:
            cause = "missed: T2/FLAIR slice"
        elif r["best_conf_below_thr"]:
            cause = "missed: found below the threshold"
        else:
            cause = "missed: not found at all"
    elif r["type"] == "wrong class":
        cause = "box with the wrong class"
    else:
        cause = "false box: loose (IoU < 0.5)" if "loose" in r["note"] else "false box: no tumor there"
    out.append({"id": r["id"], "image": r["image"], "class": r["cls"], "sequence": src[r["image"]]["sequence"], "cause": cause})
with open(RES / f"holdout_causes_{a.run}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for k, v in Counter(o["cause"] for o in out).most_common():
    print(v, k)
print(len(out), "errors")
