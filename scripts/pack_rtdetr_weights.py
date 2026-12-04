"""Pack the 12 RT-DETR-l best.pt for a release asset (04.12.2026).

    .venv/bin/python scripts/pack_rtdetr_weights.py OUT_DIR

The checkpoints were trained on a local Windows PC (pc/train_local.py). Ultralytics stores in each one the absolute
paths of the training run (train_args, model.args, model.pt_path) and the git remote of whatever repository holds its
install folder. Here the paths are made relative to the training kit folder (as scripts/export_public.py does for
args.yaml) and the git field is dropped. Tensors are not touched: every state_dict tensor is checked equal to the
original, and the copy is checked to load through eval_tests.detector() as RTDETR.

Output: OUT_DIR/rtdetr_weights.zip with colab/runs_rtdetr/<run>/weights/best.pt and SHA256SUMS (sha256 of the
packed files and of the originals the paper's numbers come from).
"""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_tests as E  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "colab" / "runs_rtdetr"
# drive letter ... \detr-prob\  or  ...\pc_kit\  -> relative to the kit folder
KIT = re.compile(r"^[A-Za-z]:[\\/].*?[\\/](?:detr-prob|pc_kit)(?:[\\/]|$)")
DRIVE = re.compile(rb"[A-Za-z]:\\\\")


def clean_str(s):
    return KIT.sub("", s)


def walk(o):
    if isinstance(o, str):
        return clean_str(o)
    if isinstance(o, dict):
        return {k: walk(v) for k, v in o.items()}
    if isinstance(o, list):
        return [walk(v) for v in o]
    if isinstance(o, tuple):
        return tuple(walk(v) for v in o)
    return o


def clean_module(model):
    for m in model.modules():
        for k, v in list(vars(m).items()):
            if not k.startswith("_") and isinstance(v, (str, dict, list, tuple)):
                setattr(m, k, walk(v))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pickle_bytes(p):
    z = zipfile.ZipFile(p)
    return z.read(next(i for i in z.infolist() if i.filename.endswith("data.pkl")))


def main(out_dir):
    out_dir = Path(out_dir)
    runs = sorted(p for p in RUNS.iterdir() if (p / "weights" / "best.pt").exists())
    assert len(runs) == 12, [r.name for r in runs]
    stage = out_dir / "stage"
    sums = []
    for run in runs:
        src = run / "weights" / "best.pt"
        ck = torch.load(str(src), map_location="cpu", weights_only=False)
        assert ck.get("optimizer") is None and ck.get("ema") is None, run.name  # stripped by ultralytics
        ref = {k: v.clone() for k, v in ck["model"].state_dict().items()}
        ck.pop("git", None)
        for k in list(ck):
            if k not in ("model", "ema"):
                ck[k] = walk(ck[k])
        clean_module(ck["model"])
        rel = Path("colab") / "runs_rtdetr" / run.name / "weights" / "best.pt"
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, str(dst))

        back = torch.load(str(dst), map_location="cpu", weights_only=False)
        sd = back["model"].state_dict()
        assert sd.keys() == ref.keys() and all(torch.equal(sd[k], ref[k]) for k in ref), run.name
        assert "git" not in back and back["train_args"]["name"] == run.name, run.name
        pk = pickle_bytes(dst)
        assert not DRIVE.search(pk) and b"Users" not in pk and b"origin" not in pk, run.name
        assert type(E.detector(dst)).__name__ == "RTDETR", run.name
        sums.append(f"{sha(dst)}  {rel.as_posix()}")
        sums.append(f"# original {sha(src)}")
        print(run.name, "ok;", back["train_args"]["data"], back["train_args"]["model"], flush=True)

    (stage / "SHA256SUMS").write_text(
        "# sha256 of the packed checkpoints; '# original' = the file before its paths were made relative and its git\n"
        "# field dropped (identical tensors), i.e. the file the paper's numbers come from\n" + "\n".join(sums) + "\n")
    zp = out_dir / "rtdetr_weights.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    print("wrote", zp, f"{zp.stat().st_size / 1e6:.0f} MB, sha256 {sha(zp)}")


if __name__ == "__main__":
    main(sys.argv[1])
