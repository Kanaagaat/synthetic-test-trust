"""RT-DETR check (03.12.2026, user decision; plan fixed in CONTEXT.md before any RT-DETR model was trained):
is the S-test's blind spot specific to YOLO11n?

    .venv/bin/python scripts/rtdetr_check.py                 # after unpacking rtdetr_runs_pc.zip to colab/runs_rtdetr

Models: RT-DETR-l (COCO weights), trained on the PC (pc/train_local.py --arch rtdetr) on the same rq2_data.zip as
the YOLO runs: variants A_full, D, A_low, C_low x seeds 0-2, checkpoints epoch0/25/50/75 + best. Run names
rtdetr_<variant>_s<seed>, so variants, model names and stats caches never mix with the YOLO ones.
Evaluation: eval_many.evaluate (same sets, pairing, matching, AP formula, cache) with eval_tests.detector picking
the RT-DETR validator (top-k, no NMS). The AP check against ultralytics' own number is reported per run.

Primary outcome (pre-registered): contrast rtdetr_D - rtdetr_A_full, seed means of best.pt, dataset scenario,
main (OpenAI) S-test, AP50; one joint bootstrap over leakage groups (2000), as eval_many.summarize.
    replicates       real difference CI < 0 and (S-test - real) difference CI > 0: the S-test again misses that
                     D is worse on real gliomas (YOLO11n: real -0.251 [-0.384, -0.113], S-test - real +0.255
                     [+0.122, +0.383])
    does not         real difference CI < 0 and (S-test - real) CI not above 0: the S-test sees D's drop, so the
                     YOLO result is architecture-specific
    undecided        real difference CI not below 0: RT-DETR's D is not clearly worse on the real test, so there
                     is nothing for the S-test to miss; reported descriptively
Secondary: the same contrast for recall@0.25 and on the Gemini S-test; A_low - A_full ("S-test does not notice
the lack of real data") and C_low - A_low; D's residual beyond scale compression (rq1_selfgen.py, reference line
fitted on rtdetr_A_full + rtdetr_A_low, all >= 25-epoch checkpoints + best); Kendall tau_b real vs S-test inside
the RT-DETR pool; and a mixed pool of the 18 YOLO and 12 RT-DETR best.pt models (candidates from both
architectures, as a clinic choosing a detector would see them): tau_b and which model each test puts first.
The mixed pool compares rankings only; it never claims one architecture is better (different machines, recipes).

Output: viz/rtdetr/summary.json (+ per-image stats cache in viz/rq1_many/stats/, names rtdetr_*)
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402
from rq1_selfgen import fit_resid  # noqa: E402

ROOT = E.ROOT
YOLO_RUNS = ("colab/runs_A", "colab/runs_BC", "colab/runs_FD")
KEYS = M.METRICS


def boot_metrics(names, recs, sets, scen, tags, n_boot):
    """Metric values of every model on every test over the same resamples of leakage groups (paired)."""
    groups = defaultdict(list)
    for i, x in enumerate(sets[scen]["real"]):
        groups[x["group"]].append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(0)
    out = {(n, t): defaultdict(list) for n in names for t in tags}
    for _ in range(n_boot):
        idx = [i for g in rng.choice(len(keys), len(keys)) for i in groups[keys[g]]]
        for n in names:
            for t in tags:
                mt = E.metrics([recs[n, scen, t][i] for i in idx])
                for k in KEYS:
                    out[n, t][k].append(mt[k])
    return {nt: {k: np.array(v) for k, v in d.items()} for nt, d in out.items()}


def verdict(c):
    real, gap = c["real_ci95"], c["s_test_minus_real_ci95"]
    if real[1] >= 0:
        return "undecided"
    return "replicates" if gap[0] > 0 else "does not replicate"


def residuals(models, recs, sets, syn, ref, same, n_boot):
    """D's (and C_low's) S-test residual beyond scale compression, as rq1_selfgen.py, on the RT-DETR models."""
    names = [m["name"] for m in models]
    var = np.array([m["variant"] for m in models])
    best = np.array([m["ckpt"] == "best" for m in models])
    ref_ix = np.isin(var, ref)
    out = {}
    for scen in M.SCENARIOS:
        b = boot_metrics(names, recs, sets, scen, ("real", syn), n_boot)
        out[scen] = {}
        for k in KEYS:
            r = np.array([E.metrics(recs[n, scen, "real"])[k] for n in names])
            s = np.array([E.metrics(recs[n, scen, syn])[k] for n in names])
            br = np.array([b[n, "real"][k] for n in names])
            bs = np.array([b[n, syn][k] for n in names])
            _, (a0, b0) = fit_resid(r, s, ref_ix, ref_ix)
            d = {"reference_fit": {"intercept": a0, "slope": b0}, "reference_real_range": [float(r[ref_ix].min()), float(r[ref_ix].max())]}
            for v in same:
                for sel, ix in (("all_ckpts", var == v), ("best", (var == v) & best)):
                    if not ix.any():
                        continue
                    pt, _ = fit_resid(r, s, ref_ix, ix)
                    bt = [fit_resid(br[:, j], bs[:, j], ref_ix, ix)[0] for j in range(br.shape[1])]
                    d[f"{v}/{sel}"] = {"n": int(ix.sum()), "real_mean": float(r[ix].mean()), "residual": pt,
                                       "residual_ci95": M.ci(bt)}
            out[scen][k] = d
    return out


def mixed_pool(models, recs, sets, syn, n_boot):
    """YOLO and RT-DETR best.pt as one set of candidates: rank agreement and the first choice of each test."""
    names = [m["name"] for m in models]
    arch = {m["name"]: m["arch"] for m in models}
    out = {}
    for scen in M.SCENARIOS:
        b = boot_metrics(names, recs, sets, scen, ("real", syn), n_boot)
        out[scen] = {}
        for k in KEYS:
            r = np.array([E.metrics(recs[n, scen, "real"])[k] for n in names])
            s = np.array([E.metrics(recs[n, scen, syn])[k] for n in names])
            br = np.array([b[n, "real"][k] for n in names])
            bs = np.array([b[n, syn][k] for n in names])
            i_r, i_s = int(np.argmax(r)), int(np.argmax(s))
            out[scen][k] = {
                "n_models": len(names), "n_rtdetr": sum(a != "yolo11n" for a in arch.values()),
                "kendall_tau_b": M.kendall_tau_b(r, s),
                "kendall_tau_b_ci95": M.ci([M.kendall_tau_b(br[:, j], bs[:, j]) for j in range(0, n_boot, 4)]),
                "real_first": {"model": names[i_r], "arch": arch[names[i_r]], "real": float(r[i_r]), "syn": float(s[i_r])},
                "syn_first": {"model": names[i_s], "arch": arch[names[i_s]], "real": float(r[i_s]), "syn": float(s[i_s])},
                "real_loss_of_syn_choice": float(r[i_r] - r[i_s]),
                "mean_by_arch": {a: {"real": float(r[[arch[n] == a for n in names]].mean()),
                                     "syn": float(s[[arch[n] == a for n in names]].mean())}
                                 for a in sorted(set(arch.values()))}}
    return out


def run_info(models):
    out = {}
    for run in sorted({m["run"] for m in models}):
        w = next(m["weights"] for m in models if m["run"] == run)
        d = json.loads((Path(w).parents[1] / "done.json").read_text())
        out[run] = {k: d.get(k) for k in ("batch_final", "nan_recovery_attempts", "minutes_this_session",
                                          "peak_gpu_memory_gb", "val_glioma", "data_zip_sha256")}
        out[run]["gpu"] = d["env"]["gpu"]
        out[run]["pretrained_sha256"] = (d.get("pretrained") or {}).get("sha256")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rt-runs", default="colab/runs_rtdetr", help="folder with rtdetr_<variant>_s<seed>/ run dirs")
    ap.add_argument("--prefix", default="rtdetr_", help="variant prefix of the RT-DETR runs (a test uses another one)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-epoch", type=int, default=25)
    ap.add_argument("--no-yolo", action="store_true", help="skip the mixed pool (code test only)")
    ap.add_argument("--out", default="viz/rtdetr/summary.json")
    a = ap.parse_args()
    p = a.prefix
    ref, same = (p + "A_full", p + "A_low"), (p + "C_low", p + "D")
    syns = ("s_test", "s_test_gemini")

    rt = [m for m in M.find_models([ROOT / a.rt_runs]) if m["variant"] != "bonus"]
    assert rt and all(m["arch"] == "rtdetr-l" for m in rt), "no RT-DETR runs found (names must start with rtdetr_)"
    yolo = [] if a.no_yolo else [m for m in M.find_models([ROOT / r for r in YOLO_RUNS])
                                 if m["variant"] != "bonus" and m["ckpt"] == "best"]
    print(len(rt), "RT-DETR models,", len(yolo), "YOLO best.pt models")
    sets, recs, other = M.evaluate(rt + yolo, ("s_test_gemini",))

    res = {"plan": "CONTEXT.md, RT-DETR check (03.12.2026)", "primary": {"contrast": f"{p}D - {p}A_full",
           "scenario": "dataset", "syn": "s_test", "metric": "AP50", "checkpoint": "best.pt, seed mean"},
           "runs": run_info(rt), "by_syn": {}}
    for syn in syns:
        s2, r2 = M.alias_syn(sets, recs, syn)
        summ = M.summarize(rt, s2, r2, other, a.boot, a.min_epoch)
        rt_pool = [m for m in rt if m["epochs"] is None or m["epochs"] >= a.min_epoch]
        res["by_syn"][syn] = {
            "rtdetr_summary": summ,
            "residuals": residuals(rt_pool, recs, sets, syn, ref, same, a.boot),
            "mixed_pool_best": mixed_pool([m for m in rt if m["ckpt"] == "best"] + yolo, recs, sets, syn, a.boot) if yolo else None}
    prim = res["by_syn"]["s_test"]["rtdetr_summary"]["rq1"]["dataset"]["variant_contrasts"].get(f"{p}D - {p}A_full")
    if prim:
        res["primary"]["result"] = prim["AP50"]
        res["primary"]["verdict"] = verdict(prim["AP50"])
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))

    # ---------------- report
    print("\nruns:")
    for run, d in res["runs"].items():
        print(f"  {run:22s} batch {d['batch_final']} NaN-recoveries {d['nan_recovery_attempts']} "
              f"{d['minutes_this_session']} min, val glioma AP50 {d['val_glioma']['AP50']:.3f}")
    s = res["by_syn"]["s_test"]["rtdetr_summary"]
    print("AP check vs ultralytics (best.pt, full real test, AP50-95):",
          max(abs(v["check_vs_ultralytics_AP50-95"]) for v in s["rq2"]["per_run"].values()))
    if prim:
        print(f"\nPRIMARY {p}D - {p}A_full, AP50: real {prim['AP50']['real']:+.3f} {np.round(prim['AP50']['real_ci95'], 3).tolist()}, "
              f"S-test - real {prim['AP50']['s_test_minus_real']:+.3f} {np.round(prim['AP50']['s_test_minus_real_ci95'], 3).tolist()}"
              f" -> {res['primary']['verdict']}")
    for syn, d in res["by_syn"].items():
        print(f"\n[{syn}]")
        for scen, dd in d["rtdetr_summary"]["rq1"].items():
            for c, cc in dd["variant_contrasts"].items():
                for k in ("AP50", "recall@0.25"):
                    v = cc[k]
                    print(f"  {scen:11s} {c:30s} {k:11s} real {v['real']:+.3f} {np.round(v['real_ci95'], 3).tolist()}  "
                          f"S-real {v['s_test_minus_real']:+.3f} {np.round(v['s_test_minus_real_ci95'], 3).tolist()}  [{verdict(v)}]")
            for k, ag in dd["aggregate"].items():
                print(f"  {scen:11s} tau_b {k:11s} {ag['kendall_tau_b']:+.2f} {np.round(ag['kendall_tau_b_ci95'], 2).tolist()} "
                      f"({ag['n_models']} RT-DETR models)")
        for scen, dd in d["residuals"].items():
            for k in ("AP50", "recall@0.25"):
                for key, v in dd[k].items():
                    if "/" in key:
                        print(f"  {scen:11s} residual {key:22s} {k:11s} {v['residual']:+.3f} {np.round(v['residual_ci95'], 3).tolist()}")
        if d["mixed_pool_best"]:
            for scen, dd in d["mixed_pool_best"].items():
                for k in ("AP50", "recall@0.25"):
                    v = dd[k]
                    print(f"  {scen:11s} mixed {k:11s} tau_b {v['kendall_tau_b']:+.2f} {np.round(v['kendall_tau_b_ci95'], 2).tolist()} | "
                          f"real picks {v['real_first']['model']}, S-test picks {v['syn_first']['model']} "
                          f"(real loss {v['real_loss_of_syn_choice']:.3f})")
    print("->", out)


if __name__ == "__main__":
    main()
