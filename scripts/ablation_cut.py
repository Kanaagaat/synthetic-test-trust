"""Ablation (01.12.2026, exploratory, not in the paper): twins of both S-tests passed through the CUT translator
"synthetic -> look of real" (pc/cut_translate.py, trained on the PC on training data only). The analysis plan was
fixed in CONTEXT.md (row "Абляция: переводчик CUT") before the translator was trained.

    .venv/bin/python scripts/ablation_cut.py ingest ~/Downloads/cut_results.zip   # unpack + verify every hash
    .venv/bin/python scripts/ablation_cut.py sheet                 # eye-check sheets: twin | translated, blind boxes
    .venv/bin/python scripts/ablation_cut.py content --lost syn_gl_st_0003,...  # record the eye check (step 0)
    .venv/bin/python scripts/ablation_cut.py check                 # steps 1-2: hallucinations on N1, fingerprint
    .venv/bin/python scripts/ablation_cut.py eval                  # val of every model on the new S-tests (cached)
    .venv/bin/python scripts/ablation_cut.py analyze               # step 3: gap, tau, residual of D, regret

Run 2 (02.12, translator with the official CUT defaults, pc/cut_translate.py --official): the same commands with
`--official` before the stage (tags *_cutf, folders generated/_ablation_cut_official, viz/ablation_cut_official).

Validation of the code without the PC: `identity` copies the original twins byte for byte as a "translation";
`--identity` before the command then works on those copies (tags *_cutid). eval + analyze must reproduce the
paper's numbers for s_test / s_test_gemini, and every paired difference "translated - original" must be 0.

Steps (as pre-registered):
  0  content: each OpenAI twin, translated, still shows its tumour inside its blind box (eyes, sheets). More than
     5 of 51 lost or moved -> the translator is unusable and the analysis stops. A lower detection rate alone is
     not a failure (that is the expected effect "the twin became harder").
  1  hallucinations: share of N1 (tumour-free synthetic twins) with a glioma box at conf >= 0.25 by the bonus
     model, before and after; a rise of more than 10 percentage points is flagged.
  2  fingerprint: AUC of the RQ3 hand-crafted classifier, real gliomas vs twins, before and after (as
     ablation_histmatch.py make); median |output - input| on real test gliomas vs on twins.
  3  all 91 checkpoints on s_test_cut and s_test_gemini_cut (same pairs, same blind boxes, only the twin pixels
     differ): gap and tau, contrasts, residual of D with the paired difference (bootstrap as in the paper),
     split-half regret and tau.
Reading: AUC drops (<= 0.75) and the residual of D stays (CI of the difference covers 0) -> the inflation comes
from content; the residual falls (CI below 0) -> from low-level texture; AUC stays high -> no conclusion.

Outputs: generated/_ablation_cut/<set>/*.jpg (+ G_final.pt), viz/ablation_cut/ (run/, sheets, *.json),
viz/rq1_many/stats/*_{s_test_cut,s_test_gemini_cut}.json, viz/rq1_many/{summary,selfgen}_<tag>.json.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402

ROOT = E.ROOT
RUNS = ["colab/runs_A", "colab/runs_BC", "colab/runs_FD"]
VARIANTS = {"cut": ("_ablation_cut", "ablation_cut", "_cut"),                       # run 1 (01.12)
            "cutf": ("_ablation_cut_official", "ablation_cut_official", "_cutf"),    # run 2, --official (02.12)
            "cutid": ("_ablation_cut_identity", "ablation_cut_identity", "_cutid")}
EXPECTED = {"s_test": 51, "s_test_gemini": 51, "s_test_neg_gl": 52, "train_full": 245, "train_low": 182}
DATA_ZIP_SHA = "cd623030b8e613e385bc8da5ceb9e5e17acecd670ef717b74cdb164c810f5dc7"
NO_LABEL = ROOT / "generated" / "s_test_neg_gl" / "_no_label.txt"  # never created: missing file = empty label
CONF = 0.25

OUTDIR = VIZ = SUFFIX = None
BASE = {}
_orig_swap = E.swap_twins


def setup(variant):
    """Choose real (cut) or identity (cutid) images and register their tags in eval_many / eval_tests."""
    global OUTDIR, VIZ, BASE, SUFFIX
    d, v, suffix = VARIANTS[variant]
    OUTDIR, VIZ, SUFFIX = ROOT / "generated" / d, ROOT / "viz" / v, suffix
    BASE = {f"s_test{suffix}": "s_test", f"s_test_gemini{suffix}": "s_test_gemini"}

    def _swap(syn, purpose="s_test_gemini", twin_labels="labels_blind"):
        if purpose in BASE:
            base = BASE[purpose]
            items = syn if base == "s_test" else _orig_swap(syn, base, twin_labels)
            out = []
            for x in items:
                if x["img"] == E.SUBSET / "images" / "test" / x["id"]:
                    out.append(x)
                    continue
                p = OUTDIR / base / x["img"].name
                if not p.exists():
                    raise SystemExit(f"missing translated twin {p}: run `ingest` (or `identity`) first")
                out.append({**x, "img": p})  # label: the original blind boxes of that twin
            return out
        return _orig_swap(syn, purpose, twin_labels)

    E.swap_twins = _swap
    M.OTHER_SYN.update({t: t for t in BASE})


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def twin_items(base):
    """Twins of one S-test in S-test order (dataset scenario), with their blind labels and groups."""
    _, syn, _ = E.build_sets(**M.SCENARIOS["dataset"])
    items = syn if base == "s_test" else _orig_swap(syn, base, "labels_blind")
    return [x for x in items if x["img"] != E.SUBSET / "images" / "test" / x["id"]]


def manifest_files(purpose, status):
    return [ROOT / r["file"] for r in csv.DictReader(open(ROOT / "generated" / "manifest.csv"))
            if r["purpose"] == purpose and r["status"] == status]


def real_test_gliomas():
    return [E.SUBSET / "images" / "test" / r["file"] for r in csv.DictReader(open(E.SUBSET / "split_manifest.csv"))
            if r["split"] == "test" and any(l.split()[0] == "0" for l in E.read_label_text(
                E.SUBSET / "labels" / "test" / (Path(r["file"]).stem + ".txt")).splitlines() if l.strip())]


def local_inputs():
    """Set -> {file name: local original}; the PC must have translated exactly these files."""
    sets = {"s_test": [x["img"] for x in twin_items("s_test")],
            "s_test_gemini": [x["img"] for x in twin_items("s_test_gemini")],
            "s_test_neg_gl": manifest_files("s_test_neg_gl", "accepted"),
            "train_full": manifest_files("train_full", "labeled"), "train_low": manifest_files("train_low", "labeled"),
            "real_test_gl": real_test_gliomas()}
    return {s: {p.name: p for p in fs} for s, fs in sets.items()}


# ---------------------------------------------------------------- ingest / identity
def ingest(zpath, force=False):
    zpath = Path(zpath).expanduser().resolve()
    if OUTDIR.exists() and not force:
        raise SystemExit(f"{OUTDIR} exists: already ingested (use --force to replace)")
    stage = ROOT / "generated" / "_cut_ingest_tmp"
    shutil.rmtree(stage, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(stage)
    meta = json.loads((stage / "translate.json").read_text())
    cfg = meta["cfg"]
    problems = []
    if meta["smoke"]:
        problems.append("these are smoke results")
    if bool(meta.get("official")) != (SUFFIX == "_cutf"):
        problems.append("official/run-1 mismatch: use --official exactly for cut_results_official.zip")
    if meta["rq2_data_zip_sha256"] != DATA_ZIP_SHA:
        problems.append("rq2_data.zip on the PC differs")
    if meta["cut_inputs_zip_sha256"] != sha256(ROOT / "pc" / "cut_inputs.zip"):
        problems.append("cut_inputs.zip on the PC differs from pc/cut_inputs.zip")
    n_epochs = cfg["n_epochs"] + cfg["n_epochs_decay"]
    rows = (stage / "losses.csv").read_text().strip().splitlines()[1:]
    epochs = [int(r.split(",")[0]) for r in rows]
    if epochs != list(range(1, n_epochs + 1)):
        problems.append(f"losses.csv epochs are not 1..{n_epochs} once each (resumed runs append; check by eye)")
    local = local_inputs()
    checked = {}
    for s, info in meta["sets"].items():
        names = {r["file"] for r in info["files"]}
        want = EXPECTED.get(s, len(local[s]))
        if len(names) != want or names != set(local[s]):
            problems.append(f"{s}: {len(names)} files, expected {want} matching the local originals")
        bad_in = [r["file"] for r in info["files"] if r["file"] in local[s] and sha256(local[s][r["file"]]) != r["input_sha256"]]
        bad_out = [r["file"] for r in info["files"] if sha256(stage / "cut_out" / s / r["file"]) != r["output_sha256"]]
        if bad_in or bad_out:
            problems.append(f"{s}: input hash mismatch {bad_in[:3]}, output hash mismatch {bad_out[:3]}")
        checked[s] = len(names)
    if problems:
        print("\n".join("PROBLEM: " + p for p in problems))
        if not force:
            shutil.rmtree(stage)
            raise SystemExit("not ingested (use --force to ingest anyway and note why in CONTEXT.md)")
    shutil.rmtree(OUTDIR, ignore_errors=True)
    shutil.rmtree(VIZ / "run", ignore_errors=True)
    OUTDIR.mkdir(parents=True)
    for s in meta["sets"]:
        shutil.move(str(stage / "cut_out" / s), str(OUTDIR / s))
    shutil.move(str(stage / "G_final.pt"), str(OUTDIR / "G_final.pt"))
    (VIZ / "run").mkdir(parents=True)
    for f in ("config.json", "env.json", "losses.csv", "translate.json"):
        shutil.move(str(stage / f), str(VIZ / "run" / f))
    shutil.move(str(stage / "samples"), str(VIZ / "run" / "samples"))
    shutil.rmtree(stage)
    note = {"zip": str(zpath), "zip_sha256": sha256(zpath), "sets": checked, "problems": problems,
            "env": meta["env"], "training_minutes_last_session": meta["training_minutes_this_session"]}
    (VIZ / "ingest.json").write_text(json.dumps(note, indent=1))
    print(json.dumps(note, indent=1))


def identity():
    """Byte copies of the original twins as a fake translation (code validation, tags *_cutid)."""
    shutil.rmtree(OUTDIR, ignore_errors=True)
    for s, files in local_inputs().items():
        if s in ("s_test", "s_test_gemini", "s_test_neg_gl"):
            (OUTDIR / s).mkdir(parents=True)
            for name, p in files.items():
                shutil.copy2(p, OUTDIR / s / name)
    print("identity copies in", OUTDIR)


# ---------------------------------------------------------------- step 0: sheets for the eye check
def yolo_boxes(label):
    return [[float(v) for v in l.split()[1:5]] for l in E.read_label_text(label).splitlines() if l.strip()]


def tile(path, boxes, w, text):
    im = Image.open(path).convert("L").resize((w, w), Image.LANCZOS).convert("RGB")
    d = ImageDraw.Draw(im)
    for x, y, bw, bh in boxes:
        d.rectangle([(x - bw / 2) * w, (y - bh / 2) * w, (x + bw / 2) * w, (y + bh / 2) * w], outline=(255, 60, 60), width=2)
    d.text((4, 4), text, fill=(255, 255, 0))
    return im


def sheet(per_page=8, w=320):
    VIZ.mkdir(parents=True, exist_ok=True)
    jobs = {base: [(x["img"], OUTDIR / base / x["img"].name, yolo_boxes(x["label"])) for x in twin_items(base)]
            for base in ("s_test", "s_test_gemini")}
    jobs["s_test_neg_gl"] = [(p, OUTDIR / "s_test_neg_gl" / n, []) for n, p in sorted(local_inputs()["s_test_neg_gl"].items())]
    for base, items in jobs.items():
        for page in range(0, len(items), per_page):
            chunk = items[page:page + per_page]
            canvas = Image.new("RGB", (4 * w, ((len(chunk) + 1) // 2) * w), (40, 40, 40))
            for k, (orig, new, boxes) in enumerate(chunk):
                r, c = divmod(k, 2)
                canvas.paste(tile(orig, boxes, w, f"{orig.stem} | original"), (2 * c * w, r * w))
                canvas.paste(tile(new, boxes, w, "translated"), ((2 * c + 1) * w, r * w))
            out = VIZ / f"sheet_{base}_p{page // per_page + 1}.jpg"
            canvas.save(out, quality=90)
            print(out)


def content(lost, note):
    lost = [s.strip() for s in lost.split(",") if s.strip()]
    names = {x["img"].stem for x in twin_items("s_test")} | {x["img"].stem for x in twin_items("s_test_gemini")}
    unknown = [s for s in lost if s not in names]
    if unknown:
        raise SystemExit(f"unknown twins: {unknown}")
    n_openai = sum(s.startswith("syn_gl_st_") for s in lost)
    res = {"lost_or_moved": lost, "n_lost_openai": n_openai, "n_lost_gemini": len(lost) - n_openai,
           "rule": "more than 5 of 51 OpenAI twins lost/moved -> stop", "stop": n_openai > 5, "note": note}
    VIZ.mkdir(parents=True, exist_ok=True)
    (VIZ / "content_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- steps 1-2: hallucinations, fingerprint
def bonus_stats(items, tag):
    y = E.write_dataset(items, f"cut_{tag}")
    st = E.val_stats(E.BONUS, y, M.OUT / "stats" / f"bonus__{tag}.json")
    return [st["images"][x["img"].name] for x in items]


def glioma_alarm(s):
    c, p = np.asarray(s["conf"], float), np.asarray(s["pred_cls"], int)
    return bool(((c >= CONF) & (p == E.GLIOMA)).any())


def check():
    import rq3_classifier as C
    suffix = SUFFIX
    res = {}
    # 1) hallucinations on N1 (bonus model)
    n1 = sorted(local_inputs()["s_test_neg_gl"].items())
    orig = [{"id": n, "img": p, "label": NO_LABEL, "group": n} for n, p in n1]
    new = [{**x, "img": OUTDIR / "s_test_neg_gl" / x["id"]} for x in orig]
    # ultralytics val cannot run on a set without any box: real test gliomas ride along, only N1 rows are used
    comp = [{"id": p.name, "img": p, "label": E.SUBSET / "labels" / "test" / (p.stem + ".txt"), "group": p.name}
            for p in real_test_gliomas()]
    a0 = np.array([glioma_alarm(s) for s in bonus_stats(orig + comp, "n1_orig")[:len(orig)]])
    a1 = np.array([glioma_alarm(s) for s in bonus_stats(new + comp, f"n1{suffix}")[:len(new)]])
    res["n1_glioma_alarm"] = {"n": len(a0), "before": float(a0.mean()), "after": float(a1.mean()),
                              "rise_pp": float(100 * (a1.mean() - a0.mean())), "only_after": int((a1 & ~a0).sum()),
                              "only_before": int((a0 & ~a1).sum()), "flag_rise_over_10pp": bool(a1.mean() - a0.mean() > 0.10)}
    # bonus model on the twins themselves (informative, not a criterion)
    res["bonus_on_twins"] = {}
    for base in ("s_test", "s_test_gemini"):
        items = twin_items(base)
        tr = [{**x, "img": OUTDIR / base / x["img"].name} for x in items]
        m0 = E.metrics([E.glioma_record(s) for s in bonus_stats(items, f"twins_{base}_orig")])
        m1 = E.metrics([E.glioma_record(s) for s in bonus_stats(tr, f"twins_{base}{suffix}")])
        res["bonus_on_twins"][base] = {"before": m0, "after": m1}
    # 2) fingerprint: RQ3 hand-crafted classifier, real gliomas vs twins (as ablation_histmatch.py make)
    rows = list(csv.DictReader(open(E.SUBSET / "split_manifest.csv")))
    real = [(E.SUBSET / "images" / s / r["file"], r["group"]) for s in ("train", "val", "test") for r in rows
            if r["split"] == s and any(l.split()[0] == "0" for l in E.read_label_text(
                E.SUBSET / "labels" / s / (Path(r["file"]).stem + ".txt")).splitlines() if l.strip())]
    Xr = np.array([C.handcrafted(p) for p, _ in real])
    gr = [g for _, g in real]
    bright_ix = C.HC_NAMES.index("hist_15")
    res["classifier_auc"] = {}
    for base in ("s_test", "s_test_gemini"):
        items = twin_items(base)
        for tag, paths in (("before", [x["img"] for x in items]), ("after", [OUTDIR / base / x["img"].name for x in items])):
            Xs = np.array([C.handcrafted(p) for p in paths])
            X, y = np.vstack([Xr, Xs]), np.r_[np.zeros(len(Xr)), np.ones(len(Xs))]
            r, _, _ = C.cv_auc(X, y, gr + [x["group"] for x in items], n_boot=500)
            r["brightest_bin_auc"] = C.auc(y, X[:, bright_ix])
            res["classifier_auc"][f"{base}/{tag}"] = r
    res["n_real_gliomas"] = len(real)
    # how much the translator changes images: real test gliomas (should be ~identity) vs twins
    local = local_inputs()
    res["median_abs_change"] = {}
    for s in ("real_test_gl", "s_test", "s_test_gemini", "s_test_neg_gl"):
        if (OUTDIR / s).is_dir():
            d = [float(np.abs(np.asarray(Image.open(OUTDIR / s / n).convert("L"), np.int16) -
                              np.asarray(Image.open(p).convert("L"), np.int16)).mean()) for n, p in sorted(local[s].items())]
            res["median_abs_change"][s] = float(np.median(d))
    # 2b (added 01.12 after the epoch-10/20 samples, before any result): where does the translator act? On a
    # synthetic training image it brightened the enhancing rim of the tumour. Mean |output - input| inside the
    # blind boxes vs on the rest of the head (original > 20, outside the boxes), and the signed shift in both.
    # Pre-set reading: median ratio inside/outside > 1.5 -> the translator edits tumours more than their
    # surroundings, so "texture vs content" (step 3) cannot be read cleanly.
    res["where_change"] = {}
    for base in ("s_test", "s_test_gemini"):
        rows = []
        for x in twin_items(base):
            a = np.asarray(Image.open(x["img"]).convert("L"), np.float64)
            b = np.asarray(Image.open(OUTDIR / base / x["img"].name).convert("L"), np.float64)
            box = np.zeros(a.shape, bool)
            for cx, cy, bw, bh in yolo_boxes(x["label"]):
                box[max(0, int((cy - bh / 2) * 512)):int(np.ceil((cy + bh / 2) * 512)),
                    max(0, int((cx - bw / 2) * 512)):int(np.ceil((cx + bw / 2) * 512))] = True
            head = (a > 20) & ~box
            d = b - a
            if box.any() and head.any():
                rows.append({"in_abs": np.abs(d[box]).mean(), "out_abs": np.abs(d[head]).mean(),
                             "in_shift": d[box].mean(), "out_shift": d[head].mean()})
        med = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        ratios = [r["in_abs"] / r["out_abs"] for r in rows if r["out_abs"] > 0]
        med["ratio_in_out_median"] = float(np.median(ratios)) if ratios else float("nan")
        med["flag_tumour_edited_more"] = bool(ratios) and med["ratio_in_out_median"] > 1.5
        res["where_change"][base] = med
    VIZ.mkdir(parents=True, exist_ok=True)
    (VIZ / "check.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "classifier_auc"}, indent=1, default=float))
    for k, v in res["classifier_auc"].items():
        print(f"AUC {k:22s} {v['auc']:.3f} {np.round(v['ci95'], 3).tolist()}  brightest-bin {v['brightest_bin_auc']:.3f}")


# ---------------------------------------------------------------- step 3: eval + analyze (mirrors ablation_histmatch.py)
def all_models():
    return M.find_models([ROOT / r for r in RUNS])


def evaluate():
    return M.evaluate(all_models(), tuple(BASE))


def analyze():
    import regret as R
    import rq1_selfgen as SG
    tags = list(BASE)
    pairs = [(BASE[t], t) for t in tags]
    models = all_models()
    sets, recs, other = M.evaluate(models, ("s_test_gemini", *tags))
    out = {}
    for tag in ("s_test", "s_test_gemini", *tags):
        s2, r2 = M.alias_syn(sets, recs, tag)
        res = M.summarize(models, s2, r2, other, 2000, 25)
        if tag in BASE:
            (M.OUT / f"summary_{tag}.json").write_text(json.dumps({"syn_set": tag, **res}, indent=1))
        d = res["rq1"]["dataset"]
        out[tag] = {"aggregate": {k: {"mean_gap": a["mean_gap"], "mean_gap_ci95": a["mean_gap_ci95"],
                                      "kendall_tau_b": a["kendall_tau_b"], "kendall_tau_b_ci95": a["kendall_tau_b_ci95"]}
                                  for k, a in d["aggregate"].items()},
                    "contrasts": {c: {k: {kk: v[kk] for kk in ("real", "s_test", "s_test_minus_real", "s_test_minus_real_ci95")}
                                      for k, v in cc.items()} for c, cc in d["variant_contrasts"].items()}}
    for a, b in pairs:
        SG.main(n_boot=2000, syns=(a, b))
        sg = json.loads((M.OUT / f"selfgen_{b}.json").read_text())["scenarios"]["dataset"]
        out[f"residual {b} vs {a}"] = {
            k: {key: {"orig": sg[a][k][key]["residual"], "orig_ci95": sg[a][k][key]["residual_ci95"],
                      "new": sg[b][k][key]["residual"], "new_ci95": sg[b][k][key]["residual_ci95"],
                      "diff": sg[f"{b} - {a}"][k][key]["residual_diff"],
                      "diff_ci95": sg[f"{b} - {a}"][k][key]["residual_diff_ci95"],
                      "s_mean_orig": sg[a][k][key]["s_test_mean"], "s_mean_new": sg[b][k][key]["s_test_mean"],
                      "real_mean": sg[a][k][key]["real_mean"]}
                for key in ("A_full/best", "A_low/best", "B_low/best", "C_low/best", "C_full/best", "D/best")}
            for k in ("AP50", "recall@0.25")}
    tests = ("real", "s_test", "s_test_gemini", *tags)
    R.TESTS = tests
    real, syn, _ = E.build_sets(**M.SCENARIOS["dataset"])
    tsets = {"real": real, "s_test": syn, "s_test_gemini": E.swap_twins(syn, "s_test_gemini", "labels_blind"),
             **{t: E.swap_twins(syn, t, "labels_blind") for t in tags}}
    rqm = [m for m in models if m["variant"] != "bonus"]
    data = {}
    for m in rqm:
        for t, items in tsets.items():
            st = json.loads((M.OUT / "stats" / f"{m['name'].replace('@', '__')}__dataset_{t}.json").read_text())["images"]
            imgs = [st[x["img"].name] for x in items]
            rec = [E.glioma_record(s) for s in imgs]
            data[m["name"], t] = {"rec": rec, "n_gt": np.array([r["n_gt"] for r in rec]),
                                  "hit": np.array([int(r["tp"][r["conf"] >= 0.25, 0].sum()) for r in rec]),
                                  "tumor_free": np.array([len(s["target_cls"]) == 0 for s in imgs]),
                                  "any_alarm": np.array([any(c >= 0.25 for c in s["conf"]) for s in imgs]),
                                  "glioma_alarm": np.array([bool((r["conf"] >= 0.25).any()) for r in rec])}
    groups = defaultdict(list)
    for i, x in enumerate(real):
        groups[x["group"]].append(i)
    best18 = [m["name"] for m in rqm if m["ckpt"] == "best"]
    all72 = [m["name"] for m in rqm if m["epochs"] is None or m["epochs"] >= 25]
    pools = {"best18": best18, "best15_noD": [n for n in best18 if R.variant_of(n) != "D"]}
    out["regret"] = {}
    for p, names in pools.items():
        res = R.analyse(names, data, groups, len(real), np.random.default_rng(0))
        out["regret"][p] = {k: {t: {kk: res[k]["split_half"][t].get(kk) for kk in
                                    ("regret_mean", "regret_range95", "share_of_splits_choosing_D",
                                     "share_of_splits_syn_worse_on_missed")}
                                for t in tests} for k in res}
    keys = sorted(groups)
    n_gt = data[all72[0], "real"]["n_gt"]
    strata = [[k for k in keys if n_gt[groups[k]].sum() > 0], [k for k in keys if n_gt[groups[k]].sum() == 0]]
    rng = np.random.default_rng(1)
    tpools = {"all72": all72, "all60_noD": [n for n in all72 if R.variant_of(n) != "D"], "best18": best18}
    acc = defaultdict(list)
    for _ in range(1000):
        ha, hb = [], []
        for st in strata:
            perm = rng.permutation(len(st))
            cut = len(st) // 2 + (rng.random() < 0.5) * (len(st) % 2)
            ha += [st[j] for j in perm[:cut]]
            hb += [st[j] for j in perm[cut:]]
        A = [i for g in ha for i in groups[g]]
        B = [i for g in hb for i in groups[g]]
        full = {(t, h): {n: E.metrics([data[n, t]["rec"][i] for i in idx]) for n in all72}
                for t, h, idx in [("real", "A", A), ("real", "B", B)] + [(t, "A", A) for t in tests[1:]]}
        for k in ("AP50", "recall@0.25"):
            sc = {th: {n: v[k] for n, v in d.items()} for th, d in full.items()}
            for p, names in tpools.items():
                rb = [sc["real", "B"][n] for n in names]
                rr = M.kendall_tau_b([sc["real", "A"][n] for n in names], rb)
                acc[p, k, "real"].append(rr)
                for t in tests[1:]:
                    tt = M.kendall_tau_b([sc[t, "A"][n] for n in names], rb)
                    acc[p, k, t].append(tt)
                    acc[p, k, t + " - real"].append(tt - rr)
    out["tau_split_half"] = {f"{p} | {k} | {t}": {"mean": float(np.nanmean(v)),
                                                  "range95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]}
                             for (p, k, t), v in acc.items()}
    VIZ.mkdir(parents=True, exist_ok=True)
    (VIZ / "analyze.json").write_text(json.dumps(out, indent=1))
    report(out, tags)


def report(out, tags):
    order = ("s_test", tags[0], "s_test_gemini", tags[1])
    print("\n==== level and whole-test tau (dataset boxes, 72 models)")
    for t in order:
        a = out[t]["aggregate"]
        print(f"  {t:20s} " + " | ".join(f"{k} gap {a[k]['mean_gap']:+.3f} tau {a[k]['kendall_tau_b']:.2f}" for k in ("AP50", "recall@0.25", "AP50-95")))
    print("\n==== residual over never-synthetic models (best.pt), original -> translated, paired diff")
    for key, r in out.items():
        if not key.startswith("residual"):
            continue
        print(f"  {key}")
        for k, d in r.items():
            for v, x in d.items():
                print(f"    {k:12s} {v:12s} real {x['real_mean']:.3f}  S {x['s_mean_orig']:.3f} -> {x['s_mean_new']:.3f}"
                      f" | residual {x['orig']:+.3f} -> {x['new']:+.3f}  diff {x['diff']:+.3f} {np.round(x['diff_ci95'], 3).tolist()}")
    print("\n==== contrasts (difference S-test - real, AP50 and recall)")
    for c in ("A_low - A_full", "C_low - A_full", "D - A_full", "C_full - A_full"):
        for t in order:
            cc = out[t]["contrasts"].get(c)
            if cc:
                print(f"  {c:15s} {t:20s} " + " | ".join(f"{k} real {cc[k]['real']:+.3f} S {cc[k]['s_test']:+.3f}" for k in ("AP50", "recall@0.25")))
    print("\n==== regret, split-half (missed per 100 vs the real-test choice)")
    for p, r in out["regret"].items():
        for k, d in r.items():
            for t, x in d.items():
                if t == "real":
                    continue
                print(f"  {p:10s} {k:12s} {t:20s} regret {x['regret_mean']['missed_per_100']:+5.1f}"
                      f" {np.round(x['regret_range95']['missed_per_100'], 1).tolist()} picks D {x['share_of_splits_choosing_D']:.0%}")
    print("\n==== tau on halves: real A ~ real B vs S A ~ real B")
    for key, v in out["tau_split_half"].items():
        print(f"  {key:44s} {v['mean']:+.2f} {np.round(v['range95'], 2).tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity", action="store_true", help="work on byte copies of the originals (code check)")
    ap.add_argument("--official", action="store_true", help="run 2: translator with the official CUT defaults")
    ap.add_argument("stage", choices=["ingest", "identity", "sheet", "content", "check", "eval", "analyze"])
    ap.add_argument("zip", nargs="?")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--lost", default="", help="content: comma-separated twins whose tumour was lost or moved")
    ap.add_argument("--note", default="", help="content: who looked and how")
    a = ap.parse_args()
    if a.stage == "identity" and not a.identity:
        raise SystemExit("identity copies only with --identity (they must not land in the real folder)")
    if a.identity and a.official:
        raise SystemExit("--identity and --official exclude each other")
    setup("cutid" if a.identity else "cutf" if a.official else "cut")
    if a.stage == "ingest":
        if a.identity or not a.zip:
            raise SystemExit("ingest needs the zip and no --identity")
        ingest(a.zip, a.force)
    elif a.stage == "content":
        content(a.lost, a.note)
    else:
        {"identity": identity, "sheet": sheet, "check": check, "eval": evaluate, "analyze": analyze}[a.stage]()
