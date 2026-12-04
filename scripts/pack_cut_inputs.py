"""Pack the images the CUT translator (pc/cut_translate.py) must translate besides its training data.

    .venv/bin/python scripts/pack_cut_inputs.py      # -> pc/cut_inputs.zip

Inside the zip (folder cut_inputs/):
    s_test/         the OpenAI twins exactly as the S-test uses them (eval_tests.build_sets, "dataset" scenario)
    s_test_gemini/  the Gemini twins exactly as the Gemini S-test uses them (eval_tests.swap_twins)
    s_test_neg_gl/  the synthetic tumour-free twins N1 (manifest purpose s_test_neg_gl, status accepted)
    inputs.json     file names per set and sha256 of every file
Training data of the translator (synthetic train gliomas, real train gliomas) is taken from colab/rq2_data.zip.
"""
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_many as M  # noqa: E402
import eval_tests as E  # noqa: E402

ROOT = E.ROOT
OUT = ROOT / "pc" / "cut_inputs.zip"


def twins(base):
    _, syn, _ = E.build_sets(**M.SCENARIOS["dataset"])
    items = syn if base == "s_test" else E.swap_twins(syn, base, "labels_blind")
    return [x["img"] for x in items if x["img"] != E.SUBSET / "images" / "test" / x["id"]]


def negatives():
    rows = [r for r in csv.DictReader(open(ROOT / "generated" / "manifest.csv"))
            if r["purpose"] == "s_test_neg_gl" and r["status"] == "accepted"]
    return [ROOT / r["file"] for r in rows]


def main():
    sets = {"s_test": twins("s_test"), "s_test_gemini": twins("s_test_gemini"), "s_test_neg_gl": negatives()}
    meta = {}
    stage = ROOT / "pc" / "_cut_inputs_stage"
    shutil.rmtree(stage, ignore_errors=True)
    for name, files in sets.items():
        assert len({p.name for p in files}) == len(files), f"{name}: duplicate file names"
        (stage / "cut_inputs" / name).mkdir(parents=True)
        for p in files:
            shutil.copy2(p, stage / "cut_inputs" / name / p.name)
        meta[name] = sorted(p.name for p in files)
        print(f"{name:14s} {len(files)}")
    meta["sha256"] = {f"{s}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for s, fs in sets.items() for p in fs}
    meta["source"] = {s: sorted({str(p.parent.relative_to(ROOT)) for p in fs}) for s, fs in sets.items()}
    (stage / "cut_inputs" / "inputs.json").write_text(json.dumps(meta, indent=1))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(stage))
    shutil.rmtree(stage)
    print(f"{OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
