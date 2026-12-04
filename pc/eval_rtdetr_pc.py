"""RT-DETR check, evaluation step on the PC GPU (04.12.2026).

The Mac CPU needs ~7 min per RT-DETR-l checkpoint (x ~50 checkpoints = ~6 h); the PC GPU does the same in about
an hour. This script runs the Mac's own function (scripts/eval_tests.val_stats, copied unchanged into
evalkit/scripts/) on the 7 sets that eval_many.evaluate(models, ("s_test_gemini",)) uses, and writes the per-image
stats cache under the names eval_many expects. rtdetr_check.py on the Mac then only reads this cache.
Inference runs in fp32 (ultralytics' val default half=False), workers=0 (Windows spawn would re-import this file).

    <venv python> eval_rtdetr_pc.py            in the kit folder: runs/rtdetr_*/, evalkit/{scripts,datasets}/
    -> evalkit/stats/<run>__<ckpt>__<scen>_<tag>.json, resumable (a cached file is skipped)

Added 04.12 (after the first pass): the 3 sets of the radiologist scenario (scripts/rq1_radiologist.py: the real
test gliomas and both twin sets with one radiologist's blind boxes, 49 pairs, 200 images). The 7 sets above were
already cached, so a second run only evaluates these. Their datasets are the Mac's datasets/many_radiologist_*
(checked against eval_tests.build_sets(real_labels="radiologist") before copying, symlinks resolved).
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE / "evalkit"
SETS = ("dataset_real", "dataset_s_test", "dataset_s_test_gemini",
        "samelabeler_real", "samelabeler_s_test", "samelabeler_s_test_gemini", "full_real",
        "radiologist_real", "radiologist_s_test", "radiologist_s_test_gemini")
CKPTS = ("epoch0", "epoch25", "epoch50", "epoch75", "best")


def main():
    sys.path.insert(0, str(KIT / "scripts"))
    import eval_tests as E

    detector = E.detector

    def detector_no_workers(weights):
        m = detector(weights)
        m.overrides["workers"] = 0
        return m

    E.detector = detector_no_workers
    yamls = {}
    for s in SETS:
        d = KIT / "datasets" / f"many_{s}"
        y = d / "data.yaml"
        lines = y.read_text().splitlines()
        y.write_text("\n".join([f"path: {d.as_posix()}"] + lines[1:]) + "\n")
        yamls[s] = y
    runs = sorted(p for p in (HERE / "runs").iterdir() if p.name.startswith("rtdetr_") and (p / "done.json").exists())
    jobs = [(r, c) for r in runs for c in CKPTS if (r / "weights" / f"{c}.pt").exists()]
    print(len(runs), "runs,", len(jobs), "checkpoints,", len(SETS), "sets", flush=True)
    t0 = time.time()
    for k, (r, c) in enumerate(jobs):
        for s in SETS:
            E.val_stats(r / "weights" / f"{c}.pt", yamls[s], KIT / "stats" / f"{r.name}__{c}__{s}.json")
        print(f"[{k + 1}/{len(jobs)}] {r.name}@{c} {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
