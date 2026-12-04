"""RT-DETR check with the radiologist's boxes (04.12.2026): does the main outcome hold when one radiologist boxed
the real test gliomas and both sets of twins?

    .venv/bin/python scripts/rtdetr_radiologist.py      # after the PC stats cache (pc/eval_rtdetr_pc.py) is copied in

The same computation as scripts/rtdetr_primary_quick.py (eval_many.summarize on the 12 RT-DETR best.pt, 2000 group
resamples, verdict() of rtdetr_check.py), but on the scenario of scripts/rq1_radiologist.py instead of dataset and
samelabeler: real test gliomas, OpenAI twins and Gemini twins all with the radiologist's blind boxes (49 pairs,
200 images; the 2 gliomas the rater could not see drop out with their twins). The per-image stats come from the PC GPU
(pc/eval_rtdetr_pc.py, sets radiologist_*), named as eval_many expects. Nothing here changes the dataset or
samelabeler results.

Output: viz/rtdetr/radiologist_bestonly_{s_test,s_test_gemini}.json and a printed table next to YOLO11n's
contrasts in the same scenario (viz/rq1_many/summary_radiologist*.json).

    .venv/bin/python scripts/rtdetr_radiologist.py --residuals {rtdetr,yolo} {s_test,s_test_gemini}

D's (and C_low's) residual beyond scale compression in the same scenario, with rtdetr_check.residuals (as in the
full RT-DETR analysis: models with >= 25 epochs + best, reference line refitted in each of 2000 group
resamples). RT-DETR: reference rtdetr_A_full + rtdetr_A_low (as pre-registered for RT-DETR); YOLO11n, for
comparison: reference A_full + A_low + B_low, as rq1_selfgen.py (whose own output is not touched).
Output: viz/rtdetr/radiologist_residuals_{arch}_{syn}.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
from rq1_radiologist import RAD  # noqa: E402
from rtdetr_check import YOLO_RUNS, residuals, verdict  # noqa: E402

RT_DIR = M.ROOT / "colab" / "runs_rtdetr"
OUT = M.ROOT / "viz" / "rtdetr"
YOLO = {"s_test": "summary_radiologist.json", "s_test_gemini": "summary_radiologist_s_test_gemini.json"}


def rad_sets():
    kw = RAD["radiologist"]
    real, s, missing = E.build_sets(**kw)
    print(len(real), "images,", len(missing), "real gliomas without a radiologist box or twin", flush=True)
    return {"radiologist": {"real": real, "s_test": s,
                            "s_test_gemini": E.swap_twins(s, M.OTHER_SYN["s_test_gemini"], kw["twin_labels"])},
            "full": {"real": M.full_items()}}


def load_recs(models, sets, scens):
    recs, other = {}, {}
    for m in models:
        for scen in scens:
            for tag, items in sets[scen].items():
                st = json.loads((M.OUT / "stats" / f"{m['name'].replace('@', '__')}__{scen}_{tag}.json").read_text())
                assert set(st["images"]) == {x["img"].name for x in items}, (m["name"], scen, tag)
                recs[m["name"], scen, tag] = [E.glioma_record(st["images"][x["img"].name]) for x in items]
                if scen == "full":
                    other[m["name"]] = {"ultralytics_glioma": st["ultralytics_glioma"],
                                        "images": [st["images"][x["img"].name] for x in items]}
    return recs, other


def main_residuals(arch, syn):
    M.SCENARIOS = RAD  # residuals() iterates over M.SCENARIOS
    if arch == "rtdetr":
        dirs, ref, same = [RT_DIR], ("rtdetr_A_full", "rtdetr_A_low"), ("rtdetr_C_low", "rtdetr_D")
    else:
        dirs, ref, same = [M.ROOT / r for r in YOLO_RUNS], ("A_full", "A_low", "B_low"), ("C_low", "C_full", "D")
    pool = [m for m in M.find_models(dirs) if m["variant"] != "bonus" and (m["epochs"] is None or m["epochs"] >= 25)]
    sets = rad_sets()
    recs, _ = load_recs(pool, sets, ("radiologist",))
    t0 = time.time()
    res = residuals(pool, recs, sets, syn, ref, same, 2000)["radiologist"]
    out = {"arch": arch, "syn_set": syn, "scenario": RAD["radiologist"], "n_models": len(pool), "reference": ref,
           "bootstrap": 2000, "residuals": res}
    OUT.mkdir(exist_ok=True)
    (OUT / f"radiologist_residuals_{arch}_{syn}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[{arch} {syn}] {len(pool)} models, {time.time() - t0:.0f} s", flush=True)
    for k in ("AP50", "recall@0.25", "AP50-95"):
        d = res[k]
        print(f"  {k:11s} reference real range {np.round(d['reference_real_range'], 3).tolist()}", flush=True)
        for key, v in d.items():
            if isinstance(v, dict) and "residual" in v:
                print(f"  {k:11s} residual {key:24s} {v['residual']:+.3f} {np.round(v['residual_ci95'], 3).tolist()} "
                      f"(n {v['n']}, real mean {v['real_mean']:.3f})", flush=True)


def main():
    rt = [m for m in M.find_models([RT_DIR]) if m["variant"] != "bonus" and m["ckpt"] == "best"]
    assert len(rt) == 12, len(rt)
    M.SCENARIOS = RAD  # summarize() iterates over M.SCENARIOS
    kw = RAD["radiologist"]
    sets = rad_sets()
    recs, other = load_recs(rt, sets, ("radiologist", "full"))
    OUT.mkdir(exist_ok=True)
    rows = []
    for syn in ("s_test", "s_test_gemini"):
        t0 = time.time()
        s2, r2 = M.alias_syn(sets, recs, syn)
        summ = {"syn_set": syn, "scenario": kw, **M.summarize(rt, s2, r2, other, 2000, 25)}
        (OUT / f"radiologist_bestonly_{syn}.json").write_text(json.dumps(summ, indent=1, default=float))
        print(f"[{syn}] {time.time() - t0:.0f} s; AP check vs ultralytics:",
              max(abs(v["check_vs_ultralytics_AP50-95"]) for v in summ["rq2"]["per_run"].values()), flush=True)
        yolo = json.loads((M.OUT / YOLO[syn]).read_text())["rq1"]["radiologist"]["variant_contrasts"]
        pm = summ["rq1"]["radiologist"]["per_model"]
        for c, cc in summ["rq1"]["radiologist"]["variant_contrasts"].items():
            for k in M.METRICS:
                v = cc[k]
                y = yolo.get(c.replace("rtdetr_", ""), {}).get(k)
                ys = f"  | YOLO11n real {y['real']:+.3f} S-real {y['s_test_minus_real']:+.3f} [{verdict(y)}]" if y else ""
                rows.append(f"[{syn}] {c:30s} {k:11s} real {v['real']:+.3f} {np.round(v['real_ci95'], 3).tolist()}  "
                            f"S-real {v['s_test_minus_real']:+.3f} {np.round(v['s_test_minus_real_ci95'], 3).tolist()}  "
                            f"[{verdict(v)}]{ys}")
                print(rows[-1], flush=True)
        for var in ("rtdetr_A_full", "rtdetr_A_low", "rtdetr_C_low", "rtdetr_D"):
            ns = [n for n in pm if n.startswith(var + "_s")]
            print(f"[{syn}] mean best.pt {var:14s} AP50 real {np.mean([pm[n]['real']['AP50'] for n in ns]):.3f} -> "
                  f"S-test {np.mean([pm[n]['s_test']['AP50'] for n in ns]):.3f}; recall@0.25 real "
                  f"{np.mean([pm[n]['real']['recall@0.25'] for n in ns]):.3f} -> "
                  f"S-test {np.mean([pm[n]['s_test']['recall@0.25'] for n in ns]):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--residuals", nargs=2, metavar=("ARCH", "SYN"))
    a = ap.parse_args()
    if a.residuals:
        assert a.residuals[0] in ("rtdetr", "yolo") and a.residuals[1] in ("s_test", "s_test_gemini"), a.residuals
        main_residuals(*a.residuals)
    else:
        main()
