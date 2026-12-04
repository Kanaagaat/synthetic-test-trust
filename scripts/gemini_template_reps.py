"""Does the check without repeated Gemini heads depend on which twin of each shared head is kept?

    .venv/bin/python scripts/gemini_template_reps.py        # cached per-image stats only (after gemini_template_check.py)

gemini_template_check.py keeps, in every cluster of Gemini twins that share a head, the twin whose real reference
sorts first, and re-evaluates the detectors on those exact reduced sets. Here every combination of kept twins is
tried (the cluster of 13 has 12 members in the test sets, one reference has no OpenAI twin; the two pairs have 2
each: 12 x 2 x 2 = 48 reduced sets per box scenario), using the per-image stats of the full sets restricted to the
kept images. That shortcut moved tau_b by less than 0.01 against the exact re-evaluation in gemini_template_check.py;
the regret of the shortcut for the first-sorting choice is printed next to the exact one as well.

Per scenario (dataset, radiologist) and synthetic test: min / median / max over the 48 choices of tau_b over the 72
checkpoints (AP50, recall@0.25), D's mean rank among the 18 best.pt on real images and on the S-test, and the selection
regret (regret_annotator.py partitions: 1000 split halves, seed 2403; missed real glioma boxes per 100 on half B).

Output: viz/gemini_template_reps.json (+ printed table)
"""
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
import gemini_template_check as G  # noqa: E402
import regret as R  # noqa: E402
import regret_annotator as RA  # noqa: E402


def ap50(records):
    """E.ap_from(...)[0] for the IoU 0.5 column only (same sentinels and interpolation)."""
    conf = np.concatenate([r["conf"] for r in records])
    tp = np.concatenate([r["tp"][:, 0] for r in records])
    n_gt = sum(r["n_gt"] for r in records)
    if n_gt == 0:
        return np.nan
    order = np.argsort(-conf, kind="stable")
    tpc = tp[order].cumsum()
    fpc = (~tp[order]).cumsum()
    recall = tpc / (n_gt + 1e-16)
    precision = tpc / (tpc + fpc)
    x = np.linspace(0, 1, 101)
    last = recall[-1] if len(recall) else 1.0
    mrec = np.concatenate(([0.0], recall, [last], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def fast_score(d, idx, metric):
    if metric == "AP50":
        return ap50([d["rec"][i] for i in idx])
    n = d["n_gt"][idx].sum()
    return d["hit"][idx].sum() / n if n else np.nan


def summary(v):
    v = np.asarray(v, float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def main():
    cl, _ = G.clusters()
    models = [m for m in M.find_models([M.ROOT / r for r in R.RUNS])
              if m["variant"] != "bonus" and (m["epochs"] is None or m["epochs"] >= 25)]
    names72 = [m["name"] for m in models]
    names18 = [m["name"] for m in models if m["ckpt"] == "best"]

    dsets = G.scenario_sets("dataset")
    dfull = G.load_full(names18[:1], "dataset", {"real": dsets["real"]})
    dgroups = defaultdict(list)
    for i, x in enumerate(dsets["real"]):
        dgroups[x["group"]].append(i)
    parts = list(RA.partitions(dgroups, dfull[names18[0], "real"]["n_gt"], np.random.default_rng(R.AVERAGE_SEED)))

    # the fast AP50 must equal the one regret.py uses
    rng = np.random.default_rng(5)
    for n in names18[:3]:
        for _ in range(5):
            idx = rng.choice(len(dsets["real"]), 90, replace=False)
            d = dfull[n, "real"] if n == names18[0] else G.load_full([n], "dataset", {"real": dsets["real"]})[n, "real"]
            assert abs(fast_score(d, idx, "AP50") - R.score(d, idx, "AP50")) < 1e-12
    R.score = fast_score  # used by G.regret

    exact = json.loads((R.ROOT / "viz" / "gemini_template_check.json").read_text())
    out = {"n_splits": len(parts), "scenarios": {}}
    for scen in G.SCENS:
        fsets = G.scenario_sets(scen)
        ids = [x["id"] for x in fsets["real"]]
        present = [[r for r in c if r in ids] for c in cl]
        full = G.load_full(names72, scen, fsets)
        rows = []
        for keep in itertools.product(*present):
            drop = {r for c in present for r in c} - set(keep)
            kix = [i for i, x in enumerate(ids) if x not in drop]
            sub = {k: {"rec": [v["rec"][i] for i in kix], "n_gt": v["n_gt"][kix], "hit": v["hit"][kix]} for k, v in full.items()}
            items = [fsets["real"][i] for i in kix]
            reg = G.regret(sub, items, names18, parts)
            row = {"keep": list(keep), "n_images": len(kix)}
            for syn in ("s_test", "s_test_gemini"):
                for metric in ("AP50", "recall@0.25"):
                    b = G.ranking_block(sub, names72, names18, syn, metric)
                    row[syn, metric] = {"tau72": b["tau72"], "D_real": b["D_mean_rank_real"], "D_syn": b["D_mean_rank_s_test"],
                                        "regret": reg[metric][syn]["regret_missed_per_100"],
                                        "regret_lo": reg[metric][syn]["regret_range95"][0]}
            rows.append(row)
            print(f"[{scen} {len(rows)}] keep {[k[:14] for k in keep]}", flush=True)
        so = {"n_choices": len(rows), "keep_first_cache": None, "by_test": {}}
        first = next(r for r in rows if list(r["keep"]) == [c[0] for c in present])
        for syn in ("s_test", "s_test_gemini"):
            so["by_test"][syn] = {}
            for metric in ("AP50", "recall@0.25"):
                v = [r[syn, metric] for r in rows]
                ex = exact["scenarios"][scen]["by_test"][syn][metric]
                so["by_test"][syn][metric] = {
                    **{k: summary([x[k] for x in v]) for k in ("tau72", "D_real", "D_syn", "regret", "regret_lo")},
                    "share_regret_lo_above_0": float(np.mean([x["regret_lo"] > 0 for x in v])),
                    "first_choice_cache": first[syn, metric],
                    "first_choice_exact": {"tau72": ex["reduced"]["tau72"], "regret": ex["regret_reduced"]["regret_missed_per_100"],
                                           "regret_lo": ex["regret_reduced"]["regret_range95"][0]}}
        out["scenarios"][scen] = so
    path = R.ROOT / "viz" / "gemini_template_reps.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)
    for scen, so in out["scenarios"].items():
        print(f"\n== {scen}: {so['n_choices']} choices of kept twins")
        for syn, tb in so["by_test"].items():
            for metric, e in tb.items():
                f = lambda k: f"{e[k]['min']:+.2f}..{e[k]['max']:+.2f} (med {e[k]['median']:+.2f})"  # noqa: E731
                fc, fe = e["first_choice_cache"], e["first_choice_exact"]
                print(f"  {syn:14s} {metric:11s} tau72 {f('tau72')} | D real {e['D_real']['min']:.1f}..{e['D_real']['max']:.1f} "
                      f"S {e['D_syn']['min']:.1f}..{e['D_syn']['max']:.1f} | regret {e['regret']['min']:+.1f}..{e['regret']['max']:+.1f} "
                      f"(med {e['regret']['median']:+.1f}), lower end > 0 in {e['share_regret_lo_above_0']:.0%} | first: cache "
                      f"tau {fc['tau72']:+.2f} regret {fc['regret']:+.1f} [{fc['regret_lo']:+.1f}] / exact tau {fe['tau72']:+.2f} "
                      f"regret {fe['regret']:+.1f} [{fe['regret_lo']:+.1f}]")


if __name__ == "__main__":
    main()
