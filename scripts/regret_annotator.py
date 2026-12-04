"""Sensitivity of the selection cost (regret.py, split-half) to box annotation and to hard real gliomas.

    .venv/bin/python scripts/regret_annotator.py      # cached per-image stats only (eval_many.py, rq1_visible_control.py)

The 18 best.pt detectors are chosen by glioma AP50 or recall@0.25 on half A (real images, or the same images with the
gliomas swapped for their OpenAI or Gemini twins) and judged on the real images of half B. Three scenarios, on the
SAME group partitions:
    dataset      51 pairs; real gliomas keep the dataset's boxes, twins have the author's blind boxes (paper, Table 4)
    visible      the 45 pairs whose real glioma the author could see; real gliomas keep the dataset's boxes
    samelabeler  the same 45 pairs; real gliomas relabeled blind by the author, so real and synthetic boxes come from
                 one annotator (also the real half B is judged with these boxes)
Partitions: stratified halves of the 138 test groups of the dataset scenario (37 groups with a glioma, 101 without),
drawn as in regret.py --average-scores (seed 2403), so the dataset row repeats its individual-selector numbers; the
visible and samelabeler scenarios use the same partitions restricted to their images. Outcomes on real half B: missed
annotated glioma boxes per 100 at confidence 0.25, and glioma AP50. Ranges are the 2.5-97.5% spread over splits.

Output: viz/regret_annotator.json (+ printed table)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
import regret as R  # noqa: E402

TESTS = ("real", "s_test", "s_test_gemini")
SCENARIOS = {
    "dataset": dict(twin_labels="labels_blind", require_both=False, real_labels="dataset"),
    "visible": dict(twin_labels="labels_blind", require_both=False, real_labels="dataset_subset"),
    "samelabeler": dict(twin_labels="labels_blind", require_both=False, real_labels="blind"),
    # 04.12.2026: real gliomas and both twin sets boxed blind by a radiologist (rq1_radiologist.py fills the cache)
    "radiologist": dict(twin_labels="labels_radiologist", require_both=False, real_labels="radiologist"),
}


def load(names):
    out = {}
    for scen, kw in SCENARIOS.items():
        real, syn, _ = E.build_sets(**kw)
        sets = {"real": real, "s_test": syn, "s_test_gemini": E.swap_twins(syn, "s_test_gemini", kw["twin_labels"])}
        data = {}
        for n in names:
            for t, items in sets.items():
                cache = M.OUT / "stats" / f"{n.replace('@', '__')}__{scen}_{t}.json"
                if not cache.exists():
                    raise SystemExit(f"missing {cache.name}: run eval_many.py (--syn s_test_gemini) and rq1_visible_control.py")
                st = json.loads(cache.read_text())["images"]
                rec = [E.glioma_record(st[x["img"].name]) for x in items]
                data[n, t] = {"rec": rec, "n_gt": np.array([r["n_gt"] for r in rec]),
                              "hit": np.array([int(r["tp"][r["conf"] >= 0.25, 0].sum()) for r in rec])}
        groups = defaultdict(list)
        for i, x in enumerate(real):
            groups[x["group"]].append(i)
        out[scen] = (data, groups)
    return out


def partitions(groups, n_gt, rng, n_split=R.N_SPLIT):
    """Same draws as regret.split_halves, but returns the group keys of the two halves."""
    keys = sorted(groups)
    strata = [[k for k in keys if n_gt[groups[k]].sum() > 0], [k for k in keys if n_gt[groups[k]].sum() == 0]]
    for _ in range(n_split):
        half_a, half_b = [], []
        for st in strata:
            perm = rng.permutation(len(st))
            cut = len(st) // 2 + (rng.random() < 0.5) * (len(st) % 2)
            half_a += [st[j] for j in perm[:cut]]
            half_b += [st[j] for j in perm[cut:]]
        yield half_a, half_b


def main():
    models = [m for m in M.find_models([R.ROOT / r for r in R.RUNS]) if m["variant"] != "bonus" and m["ckpt"] == "best"]
    names = [m["name"] for m in models]
    is_d = np.array([R.variant_of(n) == "D" for n in names])
    loaded = load(names)
    dgroups = loaded["dataset"][1]
    dn_gt = loaded["dataset"][0][names[0], "real"]["n_gt"]
    parts = list(partitions(dgroups, dn_gt, np.random.default_rng(R.AVERAGE_SEED)))
    res = {"seed": R.AVERAGE_SEED, "splits": len(parts), "candidates": len(names), "scenarios": {}}
    for scen, (data, groups) in loaded.items():
        n_pairs = int(sum(1 for i in range(len(data[names[0], "real"]["n_gt"]))
                          if data[names[0], "real"]["n_gt"][i] > 0 or data[names[0], "s_test"]["n_gt"][i] > 0))
        res["scenarios"][scen] = {"n_images": len(data[names[0], "real"]["n_gt"]), "n_glioma_pairs": n_pairs,
                                  "n_real_glioma_boxes": int(data[names[0], "real"]["n_gt"].sum()), "by": {}}
        for metric in R.SELECT_BY:
            obs = defaultdict(list)
            for half_a, half_b in parts:
                a = np.array([i for g in half_a if g in groups for i in groups[g]])
                b = np.array([i for g in half_b if g in groups for i in groups[g]])
                miss_b = np.array([100 * (1 - data[n, "real"]["hit"][b].sum() / data[n, "real"]["n_gt"][b].sum()) for n in names])
                ap_b = np.array([E.metrics([data[n, "real"]["rec"][i] for i in b])["AP50"] for n in names])
                for t in TESTS:
                    s = np.array([R.score(data[n, t], a, metric) for n in names])
                    ch = R.top_indices(s)
                    obs[t].append((miss_b[ch].mean(), ap_b[ch].mean(), is_d[ch].mean()))
            ref = np.array(obs["real"])
            out = {}
            for t in TESTS[1:]:
                o = np.array(obs[t])
                d_miss, d_ap = o[:, 0] - ref[:, 0], o[:, 1] - ref[:, 1]
                out[t] = {"regret_missed_per_100": float(d_miss.mean()), "regret_range95": R.ci(d_miss),
                          "share_worse": float(np.mean(d_miss > 1e-9)), "ap50_half_b_diff": float(d_ap.mean()),
                          "ap50_half_b_diff_range95": R.ci(d_ap), "share_picks_D": float(o[:, 2].mean())}
            out["real"] = {"missed_per_100": float(ref[:, 0].mean()), "ap50_half_b": float(ref[:, 1].mean())}
            res["scenarios"][scen]["by"][metric] = out
    path = R.ROOT / "viz" / "regret_annotator.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", path)
    for scen, d in res["scenarios"].items():
        print(f"\n== {scen}: {d['n_images']} images, {d['n_glioma_pairs']} glioma pairs, {d['n_real_glioma_boxes']} real glioma boxes")
        for metric, o in d["by"].items():
            for t in TESTS[1:]:
                r = o[t]
                print(f"  by {metric:11s} {t:14s} regret {r['regret_missed_per_100']:+5.1f} "
                      f"{np.round(r['regret_range95'], 1).tolist()} worse {r['share_worse']:.0%} "
                      f"AP50(B) {r['ap50_half_b_diff']:+.3f} {np.round(r['ap50_half_b_diff_range95'], 3).tolist()} "
                      f"picks D {r['share_picks_D']:.0%}")


if __name__ == "__main__":
    main()
