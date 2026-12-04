"""RQ1 with the radiologist's boxes: does the S-test still misrank the detectors when an expert labels everything?

    .venv/bin/python scripts/radiologist_labels.py radiologist/export_2026-12-04.json   # once: label files
    .venv/bin/python scripts/rq1_radiologist.py                                           # val (cached) + summary

Scenario "radiologist" (eval_tests.build_sets(real_labels="radiologist", twin_labels="labels_radiologist")):
the real test gliomas, their OpenAI twins and their Gemini twins all carry the boxes of one radiologist, drawn
blind on shuffled copies (radiologist/); the 2 real gliomas the rater could not see drop out with their twins (49 pairs);
the 151 non-glioma test images keep their dataset labels. Same models, same `ultralytics val` cache layout and the
same summarize() as eval_many.py, but run on this scenario alone (with its own bootstrap generator), so
summary.json and summary_s_test_gemini.json are not touched.

Output: viz/rq1_many/summary_radiologist.json (OpenAI S-test) and summary_radiologist_s_test_gemini.json,
plus a printed comparison with the dataset and samelabeler scenarios (tau over the 72 checkpoints, tau over the
18 final models, where D lands).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402

RUNS = ["colab/runs_A", "colab/runs_BC", "colab/runs_FD"]
RAD = {"radiologist": dict(twin_labels="labels_radiologist", require_both=False, real_labels="radiologist")}


def final18(summary, scen, metric):
    """Kendall tau over the 18 best.pt models and the real-test rank of the model the S-test puts first."""
    pm = summary["rq1"][scen]["per_model"]
    names = [n for n in pm if n.endswith("@best") and n != "bonus"]
    r = np.array([pm[n]["real"][metric] for n in names])
    s = np.array([pm[n]["s_test"][metric] for n in names])
    top = names[int(np.argmax(s))]
    real_rank = int((r > pm[top]["real"][metric]).sum()) + 1
    d_ix = [i for i, n in enumerate(names) if n.startswith("D_")]
    return {"tau18": M.kendall_tau_b(r, s), "s_test_top": top, "its_real_rank": real_rank,
            "D_mean_rank_real": float(np.mean([(r > r[i]).sum() + 1 for i in d_ix])),
            "D_mean_rank_s_test": float(np.mean([(s > s[i]).sum() + 1 for i in d_ix]))}


def main(n_boot=2000, min_epoch=25):
    models = M.find_models([M.ROOT / r for r in RUNS])
    print(len(models), "models", flush=True)
    M.SCENARIOS = RAD  # evaluate() and summarize() iterate over M.SCENARIOS
    sets, recs, other = M.evaluate(models, ("s_test_gemini",))
    out = {}
    for syn, fname in (("s_test", "summary_radiologist.json"), ("s_test_gemini", "summary_radiologist_s_test_gemini.json")):
        s2, r2 = M.alias_syn(sets, recs, syn)
        res = {"syn_set": syn, "scenario": RAD["radiologist"], **M.summarize(models, s2, r2, other, n_boot, min_epoch)}
        res.pop("rq2")  # identical to summary.json (same full-test cache); not repeated here
        (M.OUT / fname).write_text(json.dumps(res, indent=1))
        out[syn] = res
        print("wrote", M.OUT / fname, flush=True)

    old = {"s_test": json.loads((M.OUT / "summary.json").read_text()),
           "s_test_gemini": json.loads((M.OUT / "summary_s_test_gemini.json").read_text())}
    print("\nscenario     test           metric       pairs  tau72 [95%]            tau18  S-test #1 (real rank)  D rank real/S")
    for syn in ("s_test", "s_test_gemini"):
        for scen, summ in (("dataset", old[syn]), ("samelabeler", old[syn]), ("radiologist", out[syn])):
            d = summ["rq1"][scen]
            for metric in ("AP50", "recall@0.25"):
                a = d["aggregate"][metric]
                f = final18(summ, scen, metric)
                print(f"{scen:12s} {syn:14s} {metric:11s} {d['n_glioma_images']:5d}  {a['kendall_tau_b']:+.2f} "
                      f"{np.round(a['kendall_tau_b_ci95'], 2).tolist()!s:16s} {f['tau18']:+.2f}  "
                      f"{f['s_test_top']:18s} ({f['its_real_rank']:2d})   {f['D_mean_rank_real']:4.1f}/{f['D_mean_rank_s_test']:4.1f}")


if __name__ == "__main__":
    main()
