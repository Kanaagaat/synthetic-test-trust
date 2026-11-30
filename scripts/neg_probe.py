"""Synthetic negatives (30.11.2026, exploratory; plan fixed in CONTEXT.md before generation and before any model
was run on these images): does a detector trained with synthetic gliomas only (D) call "glioma" on synthetic
images that contain no tumor?

    .venv/bin/python scripts/neg_probe.py sheet                # review sheets (no model involved)
    .venv/bin/python scripts/neg_probe.py accept --reject syn_neg_gl_0012,... --reason "..."
    .venv/bin/python scripts/neg_probe.py eval                 # val of every model on the new sets (cached)
    .venv/bin/python scripts/neg_probe.py analyze              # pre-registered analysis -> viz/neg_probe/

Why (review by Codex, 30.11): in D every glioma training image is synthetic while meningioma, pituitary and
tumor-free images are real, and the S-test swaps only gliomas. "Looks generated -> glioma" would explain why both
S-tests rate D as high as the best models (H). H0: D learned what a generated *tumor* looks like, not a generated
*image*. A check on real images cannot separate the two (D rarely calls glioma on real non-glioma images: 0.7%).

Sets (OpenAI, like D's training images; scripts/generate_codex.py --negative):
  N1  generated/s_test_neg_gl    one tumor-free twin per S-test reference (52 test gliomas), prompt normal_t1c_v2,
                                 acquisition variant of the glioma twin of the same reference
  N2  generated/s_test_neg_free  one twin per real tumor-free test image (45), prompt normal_twin_v1
Evaluated sets (dataset scenario; new cache tags, existing caches untouched):
  s_test_negfree  the S-test with its 45 tumor-free images swapped for their N2 twins (paired with the real test)
  s_test_negall   s_test_negfree + the N1 images as extra tumor-free images (each in its reference's group)

Primary outcome: share of N1 images with a glioma box at conf >= 0.25, best.pt, mean of the 3 seeds of a regime;
contrast D - mean(A_full, A_low, B_low); bootstrap over the reference groups (2000), the same resamples for every
model. H is supported if the 95% interval of the contrast is above 0.
Second: N2 twin minus its real original (paired), per model; contrast D - never-synthetic.
Secondary: residual of D beyond scale compression (as rq1_selfgen.py), split-half selection regret (best18) and
split-half tau (synthetic half A vs real half B, minus real A vs real B) on s_test / s_test_negfree / s_test_negall.
Prediction under H: AP50 residual and AP50 regret shrink; recall-based results do not change (recall ignores
false alarms). Under H0: D's glioma alarm rate on N1 is about that of A_full, nothing else changes.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
import generate_codex as G  # noqa: E402

ROOT = E.ROOT
RUNS = ("colab/runs_A", "colab/runs_BC", "colab/runs_FD")
PURPOSES = {"N1": "s_test_neg_gl", "N2": "s_test_neg_free"}
DIRS = {"N1": ROOT / "generated" / "s_test_neg_gl", "N2": ROOT / "generated" / "s_test_neg_free"}
TAGS = ("s_test_negfree", "s_test_negall")
NEVER = ("A_full", "A_low", "B_low")
WITH_SYN = ("C_low", "C_full", "D")
VARIANTS = NEVER + WITH_SYN
VIZ = ROOT / "viz" / "neg_probe"
CONF = 0.25
NO_LABEL = ROOT / "generated" / "s_test_neg_gl" / "_no_label.txt"  # never created: missing file = empty label
# Flagged by the user at review (30.11, "cartoonish next to the original"; no gross anatomical error found), accepted
# by the user's decision, declared before any model was run: the primary outcome is reported with and without them.
FLAGGED = {"syn_neg_gl_0035", "syn_neg_fr_0024", "syn_neg_fr_0025", "syn_neg_fr_0026",
           "syn_neg_fr_0040", "syn_neg_fr_0041", "syn_neg_fr_0042"}


def groups_of_test():
    return {r["file"]: r["group"] for r in csv.DictReader(open(E.SUBSET / "split_manifest.csv")) if r["split"] == "test"}


def accepted(which):
    """reference file -> latest accepted manifest row of this negative set (the manifest is chronological)."""
    out = {}
    for r in G.read_manifest():
        if r["purpose"] == PURPOSES[which] and r["status"] == "accepted":
            out[r["refs"]] = r
    return out


# ---------------------------------------------------------------- review (no model involved)
def ref_boxes(ref):
    p = E.SUBSET / "labels" / "test" / (Path(ref).stem + ".txt")
    return [[float(v) for v in l.split()[1:5]] for l in E.read_label_text(p).splitlines() if l.strip()]


def tile(path, boxes, color, w):
    im = Image.open(path).convert("L").resize((w, w)).convert("RGB")
    d = ImageDraw.Draw(im)
    for x, y, bw, bh in boxes:
        d.rectangle([(x - bw / 2) * w, (y - bh / 2) * w, (x + bw / 2) * w, (y + bh / 2) * w], outline=color, width=2)
    return im


def sheet(per_page=8, w=300):
    rows = G.read_manifest()
    twin = {r["refs"]: r["file"] for r in rows if r["purpose"] == "s_test" and r["status"] == "labeled"}
    for which, purpose in PURPOSES.items():
        items = [r for r in rows if r["purpose"] == purpose and r["status"] in ("unreviewed", "accepted")]
        items.sort(key=lambda r: r["file"])
        for p in range(0, len(items), per_page):
            page = items[p:p + per_page]
            img = Image.new("RGB", (3 * w, len(page) * (w + 18)), 0)
            d = ImageDraw.Draw(img)
            for i, r in enumerate(page):
                y = i * (w + 18)
                b = ref_boxes(r["refs"])
                cells = [("real " + r["refs"][:26], tile(E.SUBSET / "images" / "test" / r["refs"], b, (255, 0, 0), w))]
                if which == "N1" and r["refs"] in twin:
                    cells.append(("S-test twin (glioma)", tile(ROOT / twin[r["refs"]], [], None, w)))
                cells.append((f"{Path(r['file']).stem}  [{r['status']}]", tile(ROOT / r["file"], b, (255, 220, 0), w)))
                for j, (lab, t) in enumerate(cells):
                    x = j * w if len(cells) == 3 else (0 if j == 0 else 2 * w)
                    img.paste(t, (x, y + 18))
                    d.text((x + 3, y + 3), lab, fill=(255, 255, 255))
            out = DIRS[which] / f"review_p{p // per_page + 1:02d}.jpg"
            img.save(out, quality=88)
            print(out, len(page))


def accept(reject, reason):
    reject = {x.strip() for x in reject.split(",") if x.strip()}
    with G.manifest_lock():
        rows = G.read_manifest()
        n_acc = n_rej = 0
        for r in rows:
            if r["purpose"] in PURPOSES.values() and r["status"] == "unreviewed":
                if Path(r["file"]).stem in reject:
                    r["status"], r["rejection_reason"] = "rejected", reason
                    n_rej += 1
                else:
                    r["status"] = "accepted"
                    n_acc += 1
        G.write_manifest(rows)
    print(f"accepted {n_acc}, rejected {n_rej}")


# ---------------------------------------------------------------- sets and evaluation
def build():
    """Dataset-scenario real test and S-test (as in the paper) plus the two new synthetic sets."""
    real, syn, _ = E.build_sets(**M.SCENARIOS["dataset"])
    n2, n1, grp = accepted("N2"), accepted("N1"), groups_of_test()
    negfree, kept_real = [], []
    for x in syn:
        is_free = x["img"] == E.SUBSET / "images" / "test" / x["id"] and not E.read_label_text(x["label"]).strip()
        if is_free and x["id"] in n2:
            negfree.append({**x, "img": ROOT / n2[x["id"]]["file"]})  # label stays the empty real one
        else:
            if is_free:
                kept_real.append(x["id"])
            negfree.append(x)
    extra = [{"id": Path(r["file"]).name, "img": ROOT / r["file"], "label": NO_LABEL, "group": grp[ref], "n1_ref": ref}
             for ref, r in sorted(n1.items())]
    sets = {"real": real, "s_test": syn, "s_test_negfree": negfree, "s_test_negall": negfree + extra}
    info = {"n_N1_accepted": len(n1), "n_N2_accepted": len(n2), "tumor_free_kept_real": kept_real}
    return sets, info


def models_all():
    return [m for m in M.find_models([ROOT / r for r in RUNS])]


def evaluate():
    sets, info = build()
    print(info)
    if info["tumor_free_kept_real"]:
        print("WARNING: tumor-free images without an accepted N2 twin stay real:", info["tumor_free_kept_real"])
    yamls = {t: E.write_dataset(sets[t], f"neg_{t}") for t in TAGS}
    models = models_all()
    for k, m in enumerate(models):
        for t, y in yamls.items():
            E.val_stats(m["weights"], y, M.OUT / "stats" / f"{m['name'].replace('@', '__')}__dataset_{t}.json")
        print(f"[{k + 1}/{len(models)}] {m['name']}", flush=True)


def load_stats(models, sets):
    st = {}
    for m in models:
        for t in sets:
            cache = M.OUT / "stats" / f"{m['name'].replace('@', '__')}__dataset_{t}.json"
            if not cache.exists():
                raise SystemExit(f"missing {cache.name}: run `neg_probe.py eval` first")
            imgs = json.loads(cache.read_text())["images"]
            st[m["name"], t] = [imgs[x["img"].name] for x in sets[t]]
    return st


def alarm(s, glioma_only=True):
    c, p = np.asarray(s["conf"], float), np.asarray(s["pred_cls"], int)
    keep = c >= CONF
    if glioma_only:
        keep &= p == E.GLIOMA
    return bool(keep.any())


def max_glioma_conf(s):
    c, p = np.asarray(s["conf"], float), np.asarray(s["pred_cls"], int)
    c = c[p == E.GLIOMA]
    return float(c.max()) if len(c) else 0.0


# ---------------------------------------------------------------- analysis
def boot_groups(keys, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.choice(len(keys), len(keys)) for _ in range(n)]


def regime_means(values, names, variant):
    """values: model-name -> array over images; returns variant -> mean over its models of the per-model value."""
    return {v: float(np.mean([values[n] for n in names if variant[n] == v])) for v in VARIANTS}


def primary(best, variant, sets, st, n_boot=2000, exclude=frozenset()):
    out = {"excluded": sorted(exclude)}
    # ---- N1: tumor-free twins of the test gliomas (extra items of s_test_negall)
    neg = [i for i, x in enumerate(sets["s_test_negall"]) if "n1_ref" in x and x["img"].stem not in exclude]
    grp = [sets["s_test_negall"][i]["group"] for i in neg]
    keys = sorted(set(grp))
    by_g = defaultdict(list)
    for j, g in enumerate(grp):
        by_g[g].append(j)
    ind = {n: np.array([alarm(st[n, "s_test_negall"][i]) for i in neg], float) for n in best}
    ind_any = {n: np.array([alarm(st[n, "s_test_negall"][i], False) for i in neg], float) for n in best}
    mconf = {n: np.array([max_glioma_conf(st[n, "s_test_negall"][i]) for i in neg]) for n in best}
    point = {v: float(np.mean([ind[n].mean() for n in best if variant[n] == v])) for v in VARIANTS}
    boots = defaultdict(list)
    for res in boot_groups(keys, n_boot, 0):
        idx = np.array([j for g in res for j in by_g[keys[g]]])
        r = {v: np.mean([ind[n][idx].mean() for n in best if variant[n] == v]) for v in VARIANTS}
        never = np.mean([r[v] for v in NEVER])
        for v in WITH_SYN + ("A_full",):
            boots[f"{v} - never"].append(r[v] - never)
    never_pt = np.mean([point[v] for v in NEVER])
    out["N1"] = {
        "n_images": len(neg), "n_groups": len(keys),
        "glioma_alarm_share": point,
        "any_class_alarm_share": {v: float(np.mean([ind_any[n].mean() for n in best if variant[n] == v])) for v in VARIANTS},
        "mean_max_glioma_conf": {v: float(np.mean([mconf[n].mean() for n in best if variant[n] == v])) for v in VARIANTS},
        "per_seed_glioma_alarm_share": {n: float(ind[n].mean()) for n in best},
        "contrasts": {k: {"point": float((point[k.split(' ')[0]] - never_pt)), "ci95": M.ci(b)} for k, b in boots.items()},
    }
    # ---- N2: twins of the real tumor-free images, paired with the originals
    free = [i for i, (x, y) in enumerate(zip(sets["real"], sets["s_test_negfree"])) if x["img"] != y["img"]
            and not E.read_label_text(x["label"]).strip() and y["img"].stem not in exclude]
    grp2 = [sets["real"][i]["group"] for i in free]
    keys2 = sorted(set(grp2))
    by_g2 = defaultdict(list)
    for j, g in enumerate(grp2):
        by_g2[g].append(j)
    tw = {n: np.array([alarm(st[n, "s_test_negfree"][i]) for i in free], float) for n in best}
    rl = {n: np.array([alarm(st[n, "real"][i]) for i in free], float) for n in best}
    tw_any = {n: np.array([alarm(st[n, "s_test_negfree"][i], False) for i in free], float) for n in best}
    rl_any = {n: np.array([alarm(st[n, "real"][i], False) for i in free], float) for n in best}
    pt_tw = {v: float(np.mean([tw[n].mean() for n in best if variant[n] == v])) for v in VARIANTS}
    pt_rl = {v: float(np.mean([rl[n].mean() for n in best if variant[n] == v])) for v in VARIANTS}
    boots2 = defaultdict(list)
    for res in boot_groups(keys2, n_boot, 1):
        idx = np.array([j for g in res for j in by_g2[keys2[g]]])
        dd = {v: np.mean([tw[n][idx].mean() - rl[n][idx].mean() for n in best if variant[n] == v]) for v in VARIANTS}
        never = np.mean([dd[v] for v in NEVER])
        for v in WITH_SYN + ("A_full",):
            boots2[f"{v} - never"].append(dd[v] - never)
    dpt = {v: pt_tw[v] - pt_rl[v] for v in VARIANTS}
    never2 = np.mean([dpt[v] for v in NEVER])
    out["N2"] = {
        "n_images": len(free), "n_groups": len(keys2),
        "glioma_alarm_share_twin": pt_tw, "glioma_alarm_share_real": pt_rl, "twin_minus_real": dpt,
        "any_class_alarm_share_twin": {v: float(np.mean([tw_any[n].mean() for n in best if variant[n] == v])) for v in VARIANTS},
        "any_class_alarm_share_real": {v: float(np.mean([rl_any[n].mean() for n in best if variant[n] == v])) for v in VARIANTS},
        "contrasts_of_twin_minus_real": {k: {"point": float(dpt[k.split(' ')[0]] - never2), "ci95": M.ci(b)}
                                         for k, b in boots2.items()},
    }
    return out


def group_index(items):
    g = defaultdict(list)
    for i, x in enumerate(items):
        g[x["group"]].append(i)
    return g


def residuals(names, variant, best_flag, sets, recs, n_boot=2000):
    """D's (and C's) residual beyond scale compression on each synthetic set, as rq1_selfgen.py; one shared group
    bootstrap (groups of the real test; N1 images go with their reference's group)."""
    tags = ("real", "s_test", *TAGS)
    gi = {t: group_index(sets[t]) for t in tags}
    keys = sorted(gi["real"])
    var = np.array([variant[n] for n in names])
    ref_ix = np.isin(var, NEVER)
    pt = {t: {k: np.array([E.metrics(recs[n, t])[k] for n in names]) for k in ("AP50", "recall@0.25")} for t in tags}
    bt = {t: {k: np.zeros((n_boot, len(names))) for k in ("AP50", "recall@0.25")} for t in tags}
    rng = np.random.default_rng(0)
    for b in range(n_boot):
        res = rng.choice(len(keys), len(keys))
        for t in tags:
            idx = [i for g in res for i in gi[t][keys[g]]]
            for j, n in enumerate(names):
                mt = E.metrics([recs[n, t][i] for i in idx])
                bt[t]["AP50"][b, j], bt[t]["recall@0.25"][b, j] = mt["AP50"], mt["recall@0.25"]
    import rq1_selfgen as SG
    out = {}
    for k in ("AP50", "recall@0.25"):
        out[k] = {}
        for t in ("s_test", *TAGS):
            out[k][t] = {}
            for v in WITH_SYN:
                for sel_name, sel in (("best", (var == v) & best_flag), ("all_ckpts", var == v)):
                    est, _ = SG.fit_resid(pt["real"][k], pt[t][k], ref_ix, sel)
                    bs = np.array([SG.fit_resid(bt["real"][k][b], bt[t][k][b], ref_ix, sel)[0] for b in range(n_boot)])
                    out[k][t][f"{v}/{sel_name}"] = {"residual": est, "ci95": M.ci(bs),
                                                    "syn_mean": float(pt[t][k][sel].mean()),
                                                    "real_mean": float(pt["real"][k][sel].mean())}
                    if t != "s_test":
                        bs0 = np.array([SG.fit_resid(bt["real"][k][b], bt["s_test"][k][b], ref_ix, sel)[0]
                                        for b in range(n_boot)])
                        est0, _ = SG.fit_resid(pt["real"][k], pt["s_test"][k], ref_ix, sel)
                        out[k][t][f"{v}/{sel_name}"]["minus_s_test"] = {"point": est - est0, "ci95": M.ci(bs - bs0)}
    return out


def split_half(best, all72, variant, sets, recs, n_split=1000):
    """Selection regret (best18) and tau of a synthetic half A vs real half B minus real A vs real B (all72, best18),
    on the same stratified group partitions for every synthetic set."""
    gi = {t: group_index(sets[t]) for t in sets}
    keys = sorted(gi["real"])
    n_gt = np.array([r["n_gt"] for r in recs[best[0], "real"]])
    strata = [[k for k in keys if n_gt[gi["real"][k]].sum() > 0], [k for k in keys if n_gt[gi["real"][k]].sum() == 0]]
    rng = np.random.default_rng(1)
    hit = {n: np.array([int(r["tp"][r["conf"] >= CONF, 0].sum()) for r in recs[n, "real"]]) for n in all72}

    def sc(n, t, idx, metric):
        rr = [recs[n, t][i] for i in idx]
        if metric == "AP50":
            return E.metrics(rr)["AP50"]
        g = sum(r["n_gt"] for r in rr)
        return sum(int(r["tp"][r["conf"] >= CONF, 0].sum()) for r in rr) / g if g else np.nan

    def missed(n, idx):
        return 100 * (1 - hit[n][idx].sum() / n_gt[idx].sum())

    syn_tags = ("s_test", *TAGS)
    reg = defaultdict(list)
    tau = defaultdict(list)
    pickd = defaultdict(list)
    for _ in range(n_split):
        A, B = [], []
        for s in strata:
            perm = rng.permutation(len(s))
            cut = len(s) // 2 + (rng.random() < 0.5) * (len(s) % 2)
            A += [s[j] for j in perm[:cut]]
            B += [s[j] for j in perm[cut:]]
        ia = {t: np.array([i for g in A for i in gi[t][g]]) for t in sets}
        ib = np.array([i for g in B for i in gi["real"][g]])
        for metric in ("AP50", "recall@0.25"):
            for pool_name, pool in (("best18", best), ("all72", all72)):
                s_real_a = np.array([sc(n, "real", ia["real"], metric) for n in pool])
                s_real_b = np.array([sc(n, "real", ib, metric) for n in pool])
                base = M.kendall_tau_b(s_real_a, s_real_b)
                for t in syn_tags:
                    s_a = np.array([sc(n, t, ia[t], metric) for n in pool])
                    tau[metric, pool_name, t].append(M.kendall_tau_b(s_a, s_real_b) - base)
                    if pool_name == "best18":
                        top = lambda s: [n for n, v in zip(pool, s) if abs(v - np.nanmax(s)) < 1e-12]  # noqa: E731
                        ch, ref = top(s_a), top(s_real_a)
                        reg[metric, t].append(np.mean([missed(n, ib) for n in ch]) - np.mean([missed(n, ib) for n in ref]))
                        pickd[metric, t].append(np.mean([variant[n] == "D" for n in ch]))
    out = {"regret_best18": {}, "tau_minus_real_baseline": {}}
    for (metric, t), v in reg.items():
        v = np.array(v)
        out["regret_best18"][f"{metric}|{t}"] = {"mean": float(v.mean()), "range95": M.ci(v),
                                                 "share_worse": float(np.mean(v > 1e-9)),
                                                 "share_picks_D": float(np.mean(pickd[metric, t]))}
    for (metric, pool, t), v in tau.items():
        v = np.array(v)
        out["tau_minus_real_baseline"][f"{metric}|{pool}|{t}"] = {"mean": float(np.nanmean(v)), "range95": M.ci(v),
                                                                   "share_below_0": float(np.nanmean(v < 0))}
    return out


def analyze(n_boot=2000):
    sets, info = build()
    models = [m for m in models_all() if m["variant"] != "bonus" and (m["epochs"] is None or m["epochs"] >= 25)]
    names = [m["name"] for m in models]
    variant = {m["name"]: m["variant"] for m in models}
    best = [m["name"] for m in models if m["ckpt"] == "best"]
    best_flag = np.array([m["ckpt"] == "best" for m in models])
    st = load_stats(models, sets)
    recs = {(n, t): [E.glioma_record(s) for s in st[n, t]] for n in names for t in sets}
    out = {"info": info, "conf": CONF, "models_primary": "best.pt of 18 runs", "bootstrap": n_boot}
    out["primary"] = primary(best, variant, sets, st, n_boot)
    out["primary_without_flagged"] = primary(best, variant, sets, st, n_boot, frozenset(FLAGGED))
    out["levels"] = {t: {v: {k: float(np.mean([E.metrics(recs[n, t])[k] for n in best if variant[n] == v]))
                             for k in ("AP50", "recall@0.25")} for v in VARIANTS} for t in sets}
    out["residuals"] = residuals(names, variant, best_flag, sets, recs, n_boot)
    out["split_half"] = split_half(best, names, variant, sets, recs)
    VIZ.mkdir(parents=True, exist_ok=True)
    (VIZ / "analysis.json").write_text(json.dumps(out, indent=1))
    report(out)


def report(o):
    for key in ("primary", "primary_without_flagged"):
        print(f"\n######## {key}" + (f" (excluded: {', '.join(o[key]['excluded'])})" if o[key]["excluded"] else ""))
        report_primary(o[key])
    report_secondary(o)


def report_primary(p):
    print(f"\n== N1 ({p['N1']['n_images']} tumor-free twins of test gliomas, {p['N1']['n_groups']} groups): "
          f"share with a glioma box >= {CONF} (best.pt, mean of 3 seeds)")
    for v in VARIANTS:
        print(f"  {v:7s} glioma {100 * p['N1']['glioma_alarm_share'][v]:5.1f}%  any class "
              f"{100 * p['N1']['any_class_alarm_share'][v]:5.1f}%  mean max glioma conf {p['N1']['mean_max_glioma_conf'][v]:.3f}")
    for k, c in p["N1"]["contrasts"].items():
        print(f"  {k:16s} {100 * c['point']:+6.1f} pp  [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}]")
    q = p["N2"]
    print(f"\n== N2 ({q['n_images']} twins of real tumor-free images): glioma box share, twin vs real original")
    for v in VARIANTS:
        print(f"  {v:7s} twin {100 * q['glioma_alarm_share_twin'][v]:5.1f}%  real {100 * q['glioma_alarm_share_real'][v]:5.1f}%"
              f"  diff {100 * q['twin_minus_real'][v]:+5.1f} pp | any class twin {100 * q['any_class_alarm_share_twin'][v]:5.1f}%"
              f" real {100 * q['any_class_alarm_share_real'][v]:5.1f}%")
    for k, c in q["contrasts_of_twin_minus_real"].items():
        print(f"  {k:16s} {100 * c['point']:+6.1f} pp  [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}]")


def report_secondary(o):
    print("\n######## secondary")
    print("\n== level (best.pt, mean of seeds): AP50 / recall")
    for t, d in o["levels"].items():
        print(f"  {t:15s} " + "  ".join(f"{v} {d[v]['AP50']:.3f}/{d[v]['recall@0.25']:.3f}" for v in VARIANTS))
    print("\n== residual beyond scale compression (reference line on A_full/A_low/B_low)")
    for k, d in o["residuals"].items():
        for t, dd in d.items():
            for key in ("D/best", "D/all_ckpts", "C_low/all_ckpts", "C_full/all_ckpts"):
                r = dd[key]
                extra = (f" | minus s_test {r['minus_s_test']['point']:+.3f} {np.round(r['minus_s_test']['ci95'], 3).tolist()}"
                         if "minus_s_test" in r else "")
                print(f"  {k:11s} {t:15s} {key:16s} {r['residual']:+.3f} {np.round(r['ci95'], 3).tolist()}{extra}")
    print("\n== split-half regret, best18 (missed per 100 boxes on real half B; range = spread over splits)")
    for k, r in o["split_half"]["regret_best18"].items():
        print(f"  {k:30s} {r['mean']:+5.1f} {np.round(r['range95'], 1).tolist()} worse {r['share_worse']:.0%} picks D {r['share_picks_D']:.0%}")
    print("\n== split-half tau: synthetic half A ~ real half B minus real A ~ real B")
    for k, r in o["split_half"]["tau_minus_real_baseline"].items():
        print(f"  {k:36s} {r['mean']:+.2f} {np.round(r['range95'], 2).tolist()} below 0 in {r['share_below_0']:.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "accept", "eval", "analyze"])
    ap.add_argument("--reject", default="")
    ap.add_argument("--reason", default="")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet()
    elif a.cmd == "accept":
        accept(a.reject, a.reason)
    elif a.cmd == "eval":
        evaluate()
    else:
        analyze(a.boot)
