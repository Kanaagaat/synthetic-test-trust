"""    .venv/bin/python scripts/rtdetr_primary_quick.py colab/runs_rtdetr s_test viz/rtdetr/primary_bestonly_s_test.json

Quick primary + variant contrasts of the RT-DETR check on best.pt only (04.12, Mac on battery).
Same numbers as rtdetr_check.py's variant_contrasts: summarize()'s resamples come from one rng(0) per call and
do not depend on which models are passed; the 12 best.pt are exactly the models the contrasts use."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd() / "scripts"))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
from rtdetr_check import verdict  # noqa: E402

rt_dir, syn, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rt = [m for m in M.find_models([rt_dir]) if m["variant"] != "bonus" and m["ckpt"] == "best"]
assert len(rt) == 12, len(rt)
sets = {}
for scen, kw in M.SCENARIOS.items():
    real, s, _ = E.build_sets(**kw)
    sets[scen] = {"real": real, "s_test": s}
    sets[scen]["s_test_gemini"] = E.swap_twins(s, M.OTHER_SYN["s_test_gemini"], kw["twin_labels"])
sets["full"] = {"real": M.full_items()}
recs, other = {}, {}
for m in rt:
    for scen, d in sets.items():
        for tag, items in d.items():
            st = json.loads((M.OUT / "stats" / f"{m['name'].replace('@', '__')}__{scen}_{tag}.json").read_text())
            recs[m["name"], scen, tag] = [E.glioma_record(st["images"][x["img"].name]) for x in items]
            if scen == "full":
                other[m["name"]] = {"ultralytics_glioma": st["ultralytics_glioma"],
                                    "images": [st["images"][x["img"].name] for x in items]}
s2, r2 = M.alias_syn(sets, recs, syn)
summ = M.summarize(rt, s2, r2, other, 2000, 25)
out.write_text(json.dumps(summ, indent=1, default=float))
print("AP check vs ultralytics:", max(abs(v["check_vs_ultralytics_AP50-95"]) for v in summ["rq2"]["per_run"].values()))
for scen, dd in summ["rq1"].items():
    for c, cc in dd["variant_contrasts"].items():
        for k in M.METRICS:
            v = cc[k]
            print(f"[{syn}] {scen:11s} {c:30s} {k:11s} real {v['real']:+.3f} {np.round(v['real_ci95'], 3).tolist()}  "
                  f"S-real {v['s_test_minus_real']:+.3f} {np.round(v['s_test_minus_real_ci95'], 3).tolist()}  [{verdict(v)}]", flush=True)
