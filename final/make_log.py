"""Write final/experiments.csv: every training run of the project, including the ones that did not help.

    python final/make_log.py

Sources: done.json of each run (written by the Colab/PC training code right after training),
the bonus-project runs (Kanaagaat/brain-tumor-object-detection) and the closed CUT ablation.
"val_mAP50" is ultralytics val on the real validation split (all 3 classes) for the best.pt of the run.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = ROOT / "colab"
STUDY_COLAB = ROOT.parent / "synthetic_study" / "colab"  # RT-DETR done.json live only here

TRAIN_CMD = ("yolo detect train model={model} data=rq2_data/{variant}.yaml epochs=100 imgsz=512 batch=16 "
             "optimizer=SGD lr0=0.01 seed={seed} deterministic=True patience=50 close_mosaic=10 save_period=25")
NOTES = {
    "A_low": "baseline of the main comparison",
    "C_low": "main comparison: + synthetic gliomas",
    "B_low": "control: same number of extra images, but copies of real ones",
    "A_full": "all real data",
    "C_full": "all real + synthetic",
    "D": "negative result: no real glioma in training",
}

rows = [
    # bonus project, 16 Nov 2026 (recipe the study reuses); selection by val mAP50-95
    dict(run="bonus_baseline", date="2026-11-16", stage="bonus project", model="yolo11n.pt", variant="all real (bonus split)",
         seed=42, epochs=50, hardware="Colab Tesla T4", val_mAP50=0.934, status="done",
         note="first default-style fine-tune", command="bonus repo: train_colab.ipynb"),
    dict(run="bonus_lr0.005", date="2026-11-16", stage="bonus project", model="yolo11n.pt", variant="all real (bonus split)",
         seed=42, epochs=50, hardware="Colab Tesla T4", val_mAP50=0.950, status="done, not chosen",
         note="higher val mAP50 but lower val mAP50-95 (selection metric)", command="bonus repo: train_colab.ipynb lr0=0.005"),
    dict(run="bonus_epochs100", date="2026-11-16", stage="bonus project", model="yolo11n.pt", variant="all real (bonus split)",
         seed=42, epochs=100, hardware="Colab Tesla T4", val_mAP50=0.937, status="done, chosen",
         note="recipe reused for every run below (100 epochs)", command="bonus repo: train_colab.ipynb epochs=100"),
]


def from_done(path, stage, model, note_extra=""):
    d = json.loads(path.read_text())
    variant = d["variant"]
    hw = d["env"].get("gpu", "")
    return dict(run=d["run"], date=d.get("finished_utc", "")[:10], stage=stage, model=model, variant=variant,
                seed=d["seed"], epochs=100, hardware=hw, val_mAP50=round(d["val_all"]["mAP50"], 4),
                status="done", note=(NOTES.get(variant, "") + note_extra).strip("; "),
                command=TRAIN_CMD.format(model=model, variant=variant, seed=d["seed"]))


for folder in ("runs_A", "runs_BC", "runs_FD"):
    for p in sorted((COLAB / folder).glob("*/done.json")):
        rows.append(from_done(p, "main study (6 regimes x 3 seeds)", "yolo11n.pt"))
rows.append(from_done(COLAB / "runs_ctrl/A_full_s0_ctrl/done.json", "reproducibility control", "yolo11n.pt",
                      "; rerun of A_full_s0 on Colab: same metrics in all 100 epochs"))
rows.append(from_done(COLAB / "runs_pc/A_full_s0_pc/done.json", "reproducibility control", "yolo11n.pt",
                      "; rerun of A_full_s0 on the home PC (other GPU, Windows): val mAP50 0.941 vs 0.932,"
                      " so exact numbers depend on the GPU"))
for p in sorted((STUDY_COLAB / "runs_rtdetr").glob("*/done.json")):
    rows.append(from_done(p, "second architecture", "rtdetr-l.pt", "; RT-DETR-l, 12 runs on the home PC"))
rows += [
    dict(run="cut_v1", date="2026-12-01", stage="ablation (closed)", model="CUT image translator",
         variant="synthetic twins -> real look", seed="", epochs="100+100", hardware="NVIDIA GeForce RTX 2060 SUPER",
         val_mAP50="", status="did not work, branch closed",
         note="kept tumors (0/51 lost) but a classifier still told synthetic from real (AUC 0.95)",
         command="synthetic_study/scripts/ablation_cut.py"),
    dict(run="cut_v2_official", date="2026-12-02", stage="ablation (closed)", model="CUT image translator",
         variant="synthetic twins -> real look", seed="", epochs="200+200", hardware="NVIDIA GeForce RTX 2060 SUPER",
         val_mAP50="", status="did not work, branch closed",
         note="official settings; AUC 0.92; detector gap unchanged; stopped by the pre-set rule",
         command="synthetic_study/scripts/ablation_cut.py"),
]

out = ROOT / "final" / "experiments.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "runs ->", out)
