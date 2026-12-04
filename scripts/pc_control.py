"""Control rerun of A_full_s0 on the PC (RTX 2060 SUPER) vs the Colab runs (Tesla T4), 01.12.2026.

    .venv/bin/python scripts/pc_control.py

Question: can models trained on the PC be compared with the 18 Colab runs? Same data zip (sha cd623030...), same
settings, same torch 2.14.1+cu130 and ultralytics 8.4.190; only the GPU, OS and Python differ. Bitwise equality is
not expected. Criterion fixed on 28.11 (pc/README.md): the PC run is acceptable if its metrics on val and on the
real test lie within the spread between the Colab seeds of A_full.

Every checkpoint (epoch0/25/50/75, best) of A_full_s0_pc and of the Colab A_full_s0..s2 is evaluated on the Mac
exactly like the paper's models (eval_many.evaluate: same sets, cache, matching, AP formula). Reported per
checkpoint: real test (whole test set, dataset boxes; glioma AP50, recall@0.25, AP50-95 and ultralytics all-class
mAP), the S-test gap (dataset scenario), and the paired bootstrap of PC - Colab s0 over leakage groups next to the
seed-to-seed differences s1 - s0 and s2 - s0 (same resamples).

Output: viz/pc_control.json; per-image cache in viz/rq1_many/stats/ (new names A_full_s0_pc__*).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402

ROOT = E.ROOT
RUNS = {"A_full_s0": "colab/runs_A", "A_full_s1": "colab/runs_A", "A_full_s2": "colab/runs_A",
        "A_full_s0_pc": "colab/runs_pc"}
KEYS = ("AP50", "recall@0.25", "AP50-95")


def models():
    out = []
    for run, rd in RUNS.items():
        for c in M.CKPTS:
            w = ROOT / rd / run / "weights" / f"{c}.pt"
            assert w.exists(), w
            out.append({"name": f"{run}@{c}", "weights": w, "run": run, "variant": "A_full", "seed": None,
                        "ckpt": c, "epochs": None if c == "best" else int(c[5:]) + 1})
    return out


def main(n_boot=2000):
    ms = models()
    sets, recs, other = M.evaluate(ms)
    full = sets["full"]["real"]
    groups = defaultdict(list)
    for i, x in enumerate(full):
        groups[x["group"]].append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(0)
    boots = [[i for g in rng.choice(len(keys), len(keys)) for i in groups[keys[g]]] for _ in range(n_boot)]

    def boot(name):
        r = recs[name, "full", "real"]
        return {k: np.array([E.metrics([r[i] for i in idx])[k] for idx in boots]) for k in KEYS}

    report = {"criterion": "PC within the spread of the Colab seeds of A_full (pc/README.md, 28.11)",
              "val_done_json": {}, "checkpoints": {}}
    for run, rd in RUNS.items():
        d = json.loads((ROOT / rd / run / "done.json").read_text())
        report["val_done_json"][run] = {"val_all_mAP50-95": d["val_all"]["mAP50-95"], "val_glioma": d["val_glioma"],
                                        "gpu": d["env"]["gpu"], "minutes": d["minutes_this_session"]}
    for c in M.CKPTS:
        row = {}
        for run in RUNS:
            n = f"{run}@{c}"
            real = E.metrics(recs[n, "full", "real"])
            dr, ds = E.metrics(recs[n, "dataset", "real"]), E.metrics(recs[n, "dataset", "s_test"])
            row[run] = {"real_test": {k: real[k] for k in KEYS},
                        "ultralytics_glioma": other[n]["ultralytics_glioma"],
                        "s_test_gap": {k: ds[k] - dr[k] for k in KEYS}}
        b = {run: boot(f"{run}@{c}") for run in RUNS}
        row["paired_diff_vs_colab_s0"] = {
            run: {k: {"diff": row[run]["real_test"][k] - row["A_full_s0"]["real_test"][k],
                      "ci95": M.ci(b[run][k] - b["A_full_s0"][k])} for k in KEYS}
            for run in ("A_full_s1", "A_full_s2", "A_full_s0_pc")}
        colab = [row[f"A_full_s{s}"]["real_test"] for s in range(3)]
        row["pc_within_colab_seed_range"] = {
            k: bool(min(x[k] for x in colab) <= row["A_full_s0_pc"]["real_test"][k] <= max(x[k] for x in colab))
            for k in KEYS}
        report["checkpoints"][c] = row
    out = ROOT / "viz" / "pc_control.json"
    out.write_text(json.dumps(report, indent=1, default=float))

    print(f"{'ckpt':8s} {'run':13s} " + " ".join(f"{k:>12s}" for k in KEYS) + "   S-gap AP50  S-gap rec")
    for c, row in report["checkpoints"].items():
        for run in RUNS:
            r = row[run]
            print(f"{c:8s} {run:13s} " + " ".join(f"{r['real_test'][k]:12.3f}" for k in KEYS) +
                  f"   {r['s_test_gap']['AP50']:+.3f}      {r['s_test_gap']['recall@0.25']:+.3f}")
        for run, d in row["paired_diff_vs_colab_s0"].items():
            print(f"{'':8s} {run + ' - s0':13s} " + " ".join(
                f"{d[k]['diff']:+.3f}[{d[k]['ci95'][0]:+.2f},{d[k]['ci95'][1]:+.2f}]" for k in KEYS))
        print(f"{'':8s} PC within Colab seed range: {row['pc_within_colab_seed_range']}")
    print("->", out)


if __name__ == "__main__":
    main()
