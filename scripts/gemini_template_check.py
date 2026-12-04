"""Sensitivity check: do the RQ1 results hold when every Gemini head appears only once?

    .venv/bin/python scripts/gemini_template_check.py          # val on the reduced sets (cached), then the summary

13 of the 52 Gemini twins show one and the same axial head with different tumors, and two more pairs of Gemini twins
share a head (paper, validity checks: correlation of the 64-pixel grayscale images outside the tumor >= 0.90, tumor
masked with the radiologist's boxes; same rule as radiologist_reveal_sheets.py). Such twins are not independent
synthetic cases. Here every such cluster keeps one twin (the one whose real reference sorts first) and the others are
dropped together with their real reference and their OpenAI twin, so all three tests stay paired image by image.

Scenarios: "dataset" (the paper's main one: dataset boxes on real gliomas, the author's blind boxes on twins) and
"radiologist" (all glioma boxes by the radiologist). The reduced sets are evaluated with `ultralytics val` on these
exact sets (per-image stats of non-square images depend on the batch composition); the estimate from the full-set
cache restricted to the kept images is printed as well, to show how much the batch composition moves it.

Reported per scenario and synthetic test (OpenAI = control: its twins are not duplicated, only the images change):
  Kendall tau_b over the 72 checkpoints (>= 25 epochs + best), full set vs reduced set, and the paired difference
  (500 bootstrap draws of the full set's leakage groups; the reduced set uses the images of the drawn groups);
  tau over the 18 best.pt, the S-test's top pick and its real rank, D's mean rank on real and on the S-test;
  selection regret as regret_annotator.py (same 1000 split-half partitions, seed 2403; 18 best.pt; missed real glioma
  boxes per 100 on real half B at conf 0.25), full and reduced.

Output: viz/gemini_template_check.json (+ printed table)
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
import regret as R  # noqa: E402
import regret_annotator as RA  # noqa: E402

RAD = E.ROOT / "radiologist"
EXPORT = RAD / "export_2026-12-04.json"
TAGS = ("real", "s_test", "s_test_gemini")
SCENS = ("dataset", "radiologist")
N, THR = 64, 0.90
N_BOOT = 500


# ---------------------------------------------------------------- clusters of repeated Gemini heads
def clusters():
    key = list(csv.DictReader(open(RAD / "key" / "key.csv")))
    ann = {a["id"]: a for a in json.load(open(EXPORT))["annotations"] if a["rater"] == "r1"}
    ids = [r["id"] for r in key if r["source"] == "gemini"]
    ref = {r["id"]: r["reference"] for r in key}

    def vec(i):
        a = np.asarray(Image.open(RAD / "package" / "images" / f"{i}.jpg").convert("L").resize((N, N)), dtype=float)
        m = np.ones_like(a, bool)
        for cx, cy, w, h in ann[i]["boxes"]:
            m[int(max(0, (cy - h * 0.6) * N)):int(min(N, (cy + h * 0.6) * N) + 1),
              int(max(0, (cx - w * 0.6) * N)):int(min(N, (cx + w * 0.6) * N) + 1)] = False
        return a, m

    V = {i: vec(i) for i in ids}

    def corr(i, j):
        (a, ma), (b, mb) = V[i], V[j]
        m = ma & mb
        x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
        return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))

    par = {i: i for i in ids}

    def root(x):
        while par[x] != x:
            x = par[x]
        return x

    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if corr(ids[a], ids[b]) >= THR:
                par[root(ids[a])] = root(ids[b])
    g = defaultdict(list)
    for i in ids:
        g[root(i)].append(ref[i])
    cl = sorted((sorted(v) for v in g.values() if len(v) > 1), key=len, reverse=True)
    drop = sorted(r for c in cl for r in c[1:])
    return cl, drop


# ---------------------------------------------------------------- sets, val, records
def scenario_sets(scen, drop=()):
    kw = RA.SCENARIOS[scen]
    real, syn, _ = E.build_sets(**kw)
    keep = [i for i, x in enumerate(real) if x["id"] not in set(drop)]
    real, syn = [real[i] for i in keep], [syn[i] for i in keep]
    return {"real": real, "s_test": syn, "s_test_gemini": E.swap_twins(syn, "s_test_gemini", kw["twin_labels"])}


def records(st, items):
    rec = [E.glioma_record(st[x["img"].name]) for x in items]
    return {"rec": rec, "n_gt": np.array([r["n_gt"] for r in rec]),
            "hit": np.array([int(r["tp"][r["conf"] >= 0.25, 0].sum()) for r in rec])}


def load_full(names, scen, sets):
    """Per-image records from the full-set cache (eval_many.py / rq1_radiologist.py)."""
    out = {}
    for n in names:
        for t, items in sets.items():
            st = json.loads((M.OUT / "stats" / f"{n.replace('@', '__')}__{scen}_{t}.json").read_text())["images"]
            out[n, t] = records(st, items)
    return out


def val_reduced(models, scen, sets):
    yamls = {t: E.write_dataset(items, f"gemdedup_{scen}_{t}") for t, items in sets.items()}
    out = {}
    for k, m in enumerate(models):
        for t, y in yamls.items():
            st = E.val_stats(m["weights"], y, M.OUT / "stats" / f"{m['name'].replace('@', '__')}__gemdedup_{scen}_{t}.json")
            out[m["name"], t] = records(st["images"], sets[t])
        print(f"[{scen} {k + 1}/{len(models)}] {m['name']}", flush=True)
    return out


# ---------------------------------------------------------------- statistics
def point(data, names, t, metric, idx=None):
    return np.array([E.metrics([data[n, t]["rec"][i] for i in (range(len(data[n, t]["rec"])) if idx is None else idx)])[metric]
                     for n in names])


def ranks(v):
    return np.array([(v > x).sum() + 1 for x in v])


def ranking_block(data, names72, names18, syn, metric):
    r, s = point(data, names72, "real", metric), point(data, names72, syn, metric)
    pos18 = [names72.index(n) for n in names18]
    r18, s18 = r[pos18], s[pos18]
    top = int(np.argmax(s18))
    d_ix = [i for i, n in enumerate(names18) if R.variant_of(n) == "D"]
    rr, rs = ranks(r18), ranks(s18)
    return {"tau72": M.kendall_tau_b(r, s), "tau18": M.kendall_tau_b(r18, s18), "s_test_top": names18[top],
            "its_real_rank": int(rr[top]), "D_mean_rank_real": float(rr[d_ix].mean()),
            "D_mean_rank_s_test": float(rs[d_ix].mean())}


def boot_tau(full, red, fsets, rsets, names72, syn, metric, rng):
    """Paired bootstrap of leakage groups: tau on the full set and on the reduced set (images of the same groups)."""
    def gidx(items):
        g = defaultdict(list)
        for i, x in enumerate(items):
            g[x["group"]].append(i)
        return g
    gf, gr = gidx(fsets["real"]), gidx(rsets["real"])
    keys = sorted(gf)
    tf, tr = [], []
    for _ in range(N_BOOT):
        draw = [keys[j] for j in rng.choice(len(keys), len(keys))]
        fi = [i for g in draw for i in gf[g]]
        ri = [i for g in draw for i in gr.get(g, [])]
        tf.append(M.kendall_tau_b(point(full, names72, "real", metric, fi), point(full, names72, syn, metric, fi)))
        tr.append(M.kendall_tau_b(point(red, names72, "real", metric, ri), point(red, names72, syn, metric, ri)))
    tf, tr = np.array(tf), np.array(tr)
    return {"tau72_full_ci95": R.ci(tf), "tau72_reduced_ci95": R.ci(tr), "diff_reduced_minus_full_ci95": R.ci(tr - tf)}


def regret(data, items, names18, parts):
    groups = defaultdict(list)
    for i, x in enumerate(items):
        groups[x["group"]].append(i)
    is_d = np.array([R.variant_of(n) == "D" for n in names18])
    res = {}
    for metric in R.SELECT_BY:
        obs = defaultdict(list)
        for half_a, half_b in parts:
            a = np.array([i for g in half_a if g in groups for i in groups[g]])
            b = np.array([i for g in half_b if g in groups for i in groups[g]])
            miss_b = np.array([100 * (1 - data[n, "real"]["hit"][b].sum() / data[n, "real"]["n_gt"][b].sum()) for n in names18])
            for t in TAGS:
                ch = R.top_indices(np.array([R.score(data[n, t], a, metric) for n in names18]))
                obs[t].append((miss_b[ch].mean(), is_d[ch].mean()))
        ref = np.array(obs["real"])
        res[metric] = {}
        for t in TAGS[1:]:
            o = np.array(obs[t])
            d = o[:, 0] - ref[:, 0]
            res[metric][t] = {"regret_missed_per_100": float(d.mean()), "regret_range95": R.ci(d),
                              "share_picks_D": float(o[:, 1].mean())}
    return res


def main():
    cl, drop = clusters()
    print("clusters of Gemini twins sharing a head (real references):", [len(c) for c in cl], "-> drop", len(drop), flush=True)
    models = [m for m in M.find_models([M.ROOT / r for r in R.RUNS])
              if m["variant"] != "bonus" and (m["epochs"] is None or m["epochs"] >= 25)]
    names72 = [m["name"] for m in models]
    names18 = [m["name"] for m in models if m["ckpt"] == "best"]
    assert len(names72) == 72 and len(names18) == 18

    # split-half partitions of regret_annotator.py (stratified halves of the dataset scenario's groups, seed 2403)
    dsets = scenario_sets("dataset")
    dfull = load_full(names18[:1], "dataset", {"real": dsets["real"]})
    dgroups = defaultdict(list)
    for i, x in enumerate(dsets["real"]):
        dgroups[x["group"]].append(i)
    parts = list(RA.partitions(dgroups, dfull[names18[0], "real"]["n_gt"], np.random.default_rng(R.AVERAGE_SEED)))

    out = {"rule": f"64-px grayscale of the blind copies, tumor boxes (x1.2) masked, Pearson r >= {THR}, union-find",
           "clusters": cl, "dropped_references": drop, "n_boot": N_BOOT, "splits": len(parts), "scenarios": {}}
    annot = json.loads((R.ROOT / "viz" / "regret_annotator.json").read_text())
    for scen in SCENS:
        fsets, rsets = scenario_sets(scen), scenario_sets(scen, drop)
        assert [x["id"] for x in rsets["s_test_gemini"]] == [x["id"] for x in rsets["real"]]
        full = load_full(names72, scen, fsets)
        red = val_reduced(models, scen, rsets)
        # the full-set cache restricted to the kept images (no new val): shows the batch-composition effect
        keep = [i for i, x in enumerate(fsets["real"]) if x["id"] not in set(drop)]
        cached = {k: {"rec": [v["rec"][i] for i in keep], "n_gt": v["n_gt"][keep], "hit": v["hit"][keep]} for k, v in full.items()}
        n_pairs = lambda s: sum(1 for y, z in zip(s["real"], s["s_test"]) if y["img"] != z["img"])  # noqa: E731
        so = {"n_glioma_pairs_full": n_pairs(fsets), "n_glioma_pairs_reduced": n_pairs(rsets),
              "n_images_full": len(fsets["real"]), "n_images_reduced": len(rsets["real"]), "by_test": {}}
        rng = np.random.default_rng(0)
        reg_full, reg_red = regret(full, fsets["real"], names18, parts), regret(red, rsets["real"], names18, parts)
        for metric in R.SELECT_BY:  # the full-set regret must repeat regret_annotator.py
            for t in TAGS[1:]:
                ref = annot["scenarios"][scen]["by"][metric][t]["regret_missed_per_100"]
                assert abs(reg_full[metric][t]["regret_missed_per_100"] - ref) < 1e-9, (scen, metric, t)
        for syn in TAGS[1:]:
            tb = {}
            for metric in ("AP50", "recall@0.25"):
                tb[metric] = {"full": ranking_block(full, names72, names18, syn, metric),
                              "reduced": ranking_block(red, names72, names18, syn, metric),
                              "reduced_from_full_cache": ranking_block(cached, names72, names18, syn, metric),
                              **boot_tau(full, red, fsets, rsets, names72, syn, metric, rng),
                              "regret_full": reg_full[metric][syn], "regret_reduced": reg_red[metric][syn]}
            so["by_test"][syn] = tb
        out["scenarios"][scen] = so
        path = R.ROOT / "viz" / "gemini_template_check.json"
        path.write_text(json.dumps(out, indent=1) + "\n")
        print("wrote", path, flush=True)

    print(f"\nclusters {[len(c) for c in cl]}, dropped {len(drop)} triplets")
    for scen, so in out["scenarios"].items():
        print(f"\n== {scen}: glioma pairs {so['n_glioma_pairs_full']} -> {so['n_glioma_pairs_reduced']}, "
              f"images {so['n_images_full']} -> {so['n_images_reduced']}")
        for syn, tb in so["by_test"].items():
            for metric, e in tb.items():
                f, r, c = e["full"], e["reduced"], e["reduced_from_full_cache"]
                print(f"  {syn:14s} {metric:11s} tau72 {f['tau72']:+.2f} -> {r['tau72']:+.2f} "
                      f"{np.round(e['tau72_reduced_ci95'], 2).tolist()} (cache {c['tau72']:+.2f}; "
                      f"diff {np.round(e['diff_reduced_minus_full_ci95'], 2).tolist()}) | tau18 {f['tau18']:+.2f} -> {r['tau18']:+.2f} | "
                      f"top {r['s_test_top']} (real #{r['its_real_rank']}) | D rank real/S {r['D_mean_rank_real']:.1f}/"
                      f"{r['D_mean_rank_s_test']:.1f} (full {f['D_mean_rank_real']:.1f}/{f['D_mean_rank_s_test']:.1f}) | "
                      f"regret {e['regret_full']['regret_missed_per_100']:+.1f} -> {e['regret_reduced']['regret_missed_per_100']:+.1f} "
                      f"{np.round(e['regret_reduced']['regret_range95'], 1).tolist()}, picks D {e['regret_reduced']['share_picks_D']:.0%}")


if __name__ == "__main__":
    main()
