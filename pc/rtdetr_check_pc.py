"""RT-DETR check, full analysis on the PC CPU (04.12.2026; the Mac was on battery at university).

Runs scripts/rtdetr_check.py (copied unchanged into evalkit/scripts/ with eval_many.py, eval_tests.py,
rq1_selfgen.py) on the stats cache in evalkit/stats/ (RT-DETR: pc/eval_rtdetr_pc.py; YOLO best.pt: copied from the
Mac). Nothing is re-implemented: the slow parts of rtdetr_check.main are run as independent processes and their
results are handed back to rtdetr_check.main, which assembles, writes and prints the summary as on the Mac.

Why the split gives the same numbers: eval_many.summarize draws its resamples from one rng(0) for both scenarios,
so it runs whole (one process per synthetic test); residuals() and mixed_pool() call boot_metrics(), which starts
its own rng(0) for every scenario, so each scenario runs in its own process. 2 x (1 + 2 + 2) = 10 workers.

    <venv python> rtdetr_check_pc.py run      in the kit folder: evalkit/{scripts,stats}, analysis_inputs.json, runs/
    -> evalkit/viz/rtdetr/summary.json, log rtdetr_check_pc.log
"""
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
KIT = HERE / "evalkit"
PARTS = KIT / "parts"
sys.path.insert(0, str(KIT / "scripts"))
SYNS = ("s_test", "s_test_gemini")


class LabelText:
    """Stands in for a label path: eval_tests.read_label_text only calls exists() and read_text()."""

    def __init__(self, text):
        self.text = text

    def exists(self):
        return True

    def read_text(self):
        return self.text


def load_inputs():
    d = json.loads((HERE / "analysis_inputs.json").read_text())
    sets = {scen: {tag: [{"id": x["id"], "img": PurePosixPath(x["img"]), "label": LabelText(x["label_text"]),
                          "group": x["group"]} for x in items] for tag, items in dd.items()}
            for scen, dd in d["sets"].items()}
    for m in d["rt"]:
        m["weights"] = HERE / m["weights"]
    return sets, d["rt"], d["yolo"], d["scenarios"]


def prep():
    """The part of eval_many.evaluate after val: per-image glioma records from the cache (no val is run)."""
    import eval_many as M
    import eval_tests as E

    sets, rt, yolo, _ = load_inputs()
    recs, other = {}, {}
    for k, m in enumerate(rt + yolo):
        for scen, d in sets.items():
            for tag, items in d.items():
                st = json.loads((KIT / "stats" / f"{m['name'].replace('@', '__')}__{scen}_{tag}.json").read_text())
                recs[m["name"], scen, tag] = [E.glioma_record(st["images"][x["img"].name]) for x in items]
                if scen == "full":
                    other[m["name"]] = {"ultralytics_glioma": st["ultralytics_glioma"],
                                        "images": [st["images"][x["img"].name] for x in items]}
        print(f"prep [{k + 1}/{len(rt) + len(yolo)}] {m['name']}", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    with open(PARTS / "recs.pkl", "wb") as f:
        pickle.dump(recs, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(PARTS / "other.pkl", "wb") as f:
        pickle.dump(other, f, protocol=pickle.HIGHEST_PROTOCOL)
    assert M.OTHER_SYN == {"s_test_gemini": "s_test_gemini"}


def work(kind, syn, scen=None):
    import eval_many as M
    import rtdetr_check as R

    sets, rt, yolo, _ = load_inputs()
    recs = pickle.loads((PARTS / "recs.pkl").read_bytes())
    p = "rtdetr_"
    ref, same = (p + "A_full", p + "A_low"), (p + "C_low", p + "D")
    t0 = time.time()
    if kind == "summ":
        other = pickle.loads((PARTS / "other.pkl").read_bytes())
        s2, r2 = M.alias_syn(sets, recs, syn)
        out = M.summarize(rt, s2, r2, other, 2000, 25)
    else:
        M.SCENARIOS = {scen: M.SCENARIOS[scen]}   # this process does one scenario; boot_metrics restarts rng(0) per scenario
        if kind == "resid":
            rt_pool = [m for m in rt if m["epochs"] is None or m["epochs"] >= 25]
            out = R.residuals(rt_pool, recs, sets, syn, ref, same, 2000)
        else:
            out = R.mixed_pool([m for m in rt if m["ckpt"] == "best"] + yolo, recs, sets, syn, 2000)
    name = f"{kind}__{syn}" + (f"__{scen}" if scen else "")
    (PARTS / f"{name}.pkl").write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"done {name} in {time.time() - t0:.0f} s", flush=True)


def merge():
    """Hand the parts to rtdetr_check.main, which assembles, writes and prints everything itself."""
    import eval_many as M
    import rtdetr_check as R

    sets, rt, yolo, scens = load_inputs()
    recs = pickle.loads((PARTS / "recs.pkl").read_bytes())
    other = pickle.loads((PARTS / "other.pkl").read_bytes())
    part = lambda n: pickle.loads((PARTS / f"{n}.pkl").read_bytes())  # noqa: E731
    summ = iter([part(f"summ__{s}") for s in SYNS])
    resid = iter([{sc: part(f"resid__{s}__{sc}")[sc] for sc in scens} for s in SYNS])
    mixed = iter([{sc: part(f"mixed__{s}__{sc}")[sc] for sc in scens} for s in SYNS])
    M.find_models = lambda dirs: list(rt) if "rtdetr" in str(dirs[0]) else list(yolo)   # the 2 calls in main
    M.evaluate = lambda models, extra=(): (sets, recs, other)
    M.summarize = lambda *a, **k: next(summ)
    R.residuals = lambda *a, **k: next(resid)
    R.mixed_pool = lambda *a, **k: next(mixed)
    sys.argv = ["rtdetr_check.py", "--rt-runs", "runs_rtdetr", "--out", "viz/rtdetr/summary.json"]
    R.main()


def run():
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    me = [sys.executable, str(Path(__file__).resolve())]
    t0 = time.time()
    if not (PARTS / "other.pkl").exists():
        subprocess.run(me + ["prep"], check=True, env=env)
    _, _, _, scens = load_inputs()
    jobs = [("summ", s) for s in SYNS] + [(k, s, sc) for k in ("resid", "mixed") for s in SYNS for sc in scens]
    procs = []
    for j in jobs:
        name = "__".join(j)
        if (PARTS / f"{name}.pkl").exists():
            continue
        procs.append((name, subprocess.Popen(me + ["work", *j], env=env)))
    print(f"{len(procs)} workers started", flush=True)
    bad = [n for n, p in procs if p.wait() != 0]
    if bad:
        sys.exit(f"FAILED workers: {bad}")
    print(f"all parts in {time.time() - t0:.0f} s", flush=True)
    subprocess.run(me + ["merge"], check=True, env=env)
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"prep": prep, "work": lambda: work(*sys.argv[2:]), "merge": merge, "run": run}[cmd]()
