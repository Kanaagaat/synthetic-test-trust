"""Evaluate every trained YOLO11n run: predictions on val, test_own and test_real, threshold on val,
metrics on both tests. The main comparison (A_low vs C_low) was fixed before this script was run.

    python final/run_all.py                 # predict (needs the weights) + metrics
    python final/run_all.py --no-predict    # metrics only, from the saved prediction files

Weights: final/weights/<run>.pt for the six main runs; the other runs are read from
../synthetic_study/colab/runs_*/<run>/weights/best.pt if present (all weights: release v1.0).

Output: final/results/runs.csv     one row per run (threshold, P, R, mAP@0.5, glioma AP50 per test)
        final/results/summary.csv  mean and standard deviation over the 3 seeds of each regime
"""
import argparse
import csv
import statistics as st
from pathlib import Path

from metrics import choose_threshold, evaluate
from predict import PRED_DIR, predict

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent / "synthetic_study" / "colab"
REGIMES = {  # regime -> (folder of the Colab runs, what the training set contains)
    "A_low": ("runs_A", "real train, only 61 of 245 glioma images kept (baseline)"),
    "C_low": ("runs_BC", "A_low + 182 synthetic glioma images (the one change)"),
    "B_low": ("runs_BC", "A_low + 182 copies of its own gliomas (control: more of the same)"),
    "A_full": ("runs_A", "all real train (245 glioma images)"),
    "C_full": ("runs_FD", "A_full + 245 synthetic glioma images"),
    "D": ("runs_FD", "real train with all 245 glioma images replaced by 245 synthetic ones"),
}
SETS = ("val", "test_own", "test_real") + (("holdout",) if (ROOT / "final" / "data" / "holdout.csv").exists() else ())


def weights_of(run, folder):
    local = ROOT / "final" / "weights" / f"{run}.pt"
    return local if local.exists() else STUDY / folder / run / "weights" / "best.pt"


def main(do_predict=True):
    rows = []
    for regime, (folder, desc) in REGIMES.items():
        for seed in range(3):
            run = f"{regime}_s{seed}"
            if do_predict:
                for s in SETS:
                    if not (PRED_DIR / f"{run}__{s}.csv").exists():  # saved predictions are never overwritten
                        predict(weights_of(run, folder), s, run)
            t, f1_val = choose_threshold(PRED_DIR / f"{run}__val.csv")
            row = {"run": run, "regime": regime, "seed": seed, "conf_from_val": t, "val_F1": round(f1_val, 4)}
            for s in SETS:
                m = evaluate(s, PRED_DIR / f"{run}__{s}.csv", conf=t)
                row[f"{s}_mAP50"] = round(m["mAP50"], 4)
                row[f"{s}_glioma_AP50"] = round(m["AP50"]["Glioma"], 4)
                row[f"{s}_P"] = round(m["precision"], 4)
                row[f"{s}_R"] = round(m["recall"], 4)
            rows.append(row)
            print(row)

    out = ROOT / "final" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    metrics = [k for k in rows[0] if k.startswith(("val_", "test_", "holdout_", "conf"))]
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["regime", "training set", "n_seeds"] + [f"{k}_{x}" for k in metrics for x in ("mean", "std")])
        for regime, (_, desc) in REGIMES.items():
            rr = [r for r in rows if r["regime"] == regime]
            vals = []
            for k in metrics:
                v = [r[k] for r in rr]
                vals += [round(st.mean(v), 6), round(st.stdev(v), 6)]  # sample std over 3 seeds; 6 digits so that rounding to 3 is exact
            w.writerow([regime, desc, len(rr)] + vals)
    print("->", out / "runs.csv", out / "summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-predict", action="store_true")
    main(not ap.parse_args().no_predict)
