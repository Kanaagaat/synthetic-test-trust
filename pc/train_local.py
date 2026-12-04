"""Train RQ2 variants on a local NVIDIA GPU (RTX 2060 SUPER PC).

YOLO11n (default): the exact recipe of the Colab runs.
    python train_local.py --zip rq2_data.zip                       # control: A_full seed 0 -> runs/A_full_s0_pc
    python train_local.py --zip rq2_data.zip --variants D --seeds 0 1 2
    python train_local.py --zip rq2_data.zip --smoke               # 2-epoch check that everything works

RT-DETR-l (03.12.2026: is the S-test result specific to YOLO11n?):
    python train_local.py --zip rq2_data.zip --arch rtdetr --smoke  # code check + time and GPU memory estimate
    python train_local.py --zip rq2_data.zip --arch rtdetr          # A_full D A_low C_low x seeds 0 1 2

YOLO settings = colab/train_rq2_colab_code.py (imgsz 512, 100 epochs, batch 16, SGD 0.01, deterministic,
seeds, checkpoints every 25 epochs, validation of best.pt on the real val set). YOLO runs get the suffix
"_pc" so they never mix with the Colab runs. The first YOLO job on a new machine is the control rerun of
A_full_s0: on the Mac it is compared with the Colab A_full_s0 before any new YOLO variant is trusted.

RT-DETR-l (COCO weights of ultralytics, pinned by sha256) keeps from the YOLO recipe everything that is not
tied to the architecture: data, imgsz 512, 100 epochs, linear schedule to lr0 * 0.01 with 3 warmup epochs,
augmentation and close_mosaic, nominal batch 64 (gradient accumulation), patience, checkpoints, best.pt by val
mAP50-95. It changes only what the architecture needs:
    optimizer AdamW, lr0 1e-4, weight decay 1e-4   RT-DETR paper (Zhao et al., CVPR 2024); SGD 0.01 is the CNN recipe
    warmup_bias_lr 0                               the default 0.1 is a SGD value, 1000 x lr0 under AdamW
    batch 8 (accumulated to 64, as YOLO's 16 x 4)  8 GB card
    deterministic False                            grid_sample has no deterministic CUDA kernel: RT-DETR runs are
                                                   not bit-reproducible; seeds still fix initialisation and data order
    workers 4                                      6-core CPU
RT-DETR runs are named rtdetr_<variant>_s<seed> (no suffix: they all come from this PC). They are compared with
each other, and pooled with the YOLO models only as candidates in the ranking question (never as "which
architecture is better").

Interrupted runs resume from last.pt. At the end everything done is packed into rq2_runs_pc.zip (YOLO) or
rtdetr_runs_pc.zip (RT-DETR): optimizer stripped, no last.pt. Evaluation stays on the Mac.
"""
import argparse
import hashlib
import json
import platform
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

SETTINGS = dict(imgsz=512, epochs=100, batch=16, optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937,
                weight_decay=0.0005, warmup_epochs=3.0, cos_lr=False, patience=50, deterministic=True,
                close_mosaic=10, workers=2, save_period=25, plots=False)
SETTINGS_RTDETR = dict(imgsz=512, epochs=100, batch=8, optimizer="AdamW", lr0=0.0001, lrf=0.01, momentum=0.9,
                       weight_decay=0.0001, warmup_epochs=3.0, warmup_bias_lr=0.0, cos_lr=False, patience=50,
                       deterministic=False, close_mosaic=10, workers=4, save_period=25, plots=False)
VAL = dict(conf=0.001, iou=0.7, batch=16)
COCO = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
COCO_RTDETR = "https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt"
# rtdetr-l.pt as downloaded on the Mac on 03.12.2026 (66,511,432 bytes); the PC must train from the same file
RTDETR_SHA256 = "6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f"
ARCH = {
    "yolo": dict(settings=SETTINGS, url=COCO, weights="yolo11n.pt", sha256=None, prefix="", tag="_pc",
                 variants=["A_full"], seeds=[0], zip="rq2_runs_pc", smoke=dict(epochs=2, fraction=0.05, save_period=1)),
    "rtdetr": dict(settings=SETTINGS_RTDETR, url=COCO_RTDETR, weights="rtdetr-l.pt", sha256=RTDETR_SHA256,
                   prefix="rtdetr_", tag="", variants=["A_full", "D", "A_low", "C_low"], seeds=[0, 1, 2],
                   zip="rtdetr_runs_pc", smoke=dict(epochs=2, fraction=0.1, save_period=1)),
}


def hold_lock(folder):
    """One run at a time per work folder: two runs in one folder overwrite each other's data and checkpoints
    (happened on 01.12 with A_full_s0_pc). The OS releases the lock when the process ends, also after a crash."""
    import os
    f = open(folder / ".lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"STOP: another run is already working in {folder}. Only one window may run "
                         "train_local.py or cut_translate.py at a time; let it finish or close it, then run again.")
    return f


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dst):
    """Download to a .part file first, so a broken download never looks like a finished one."""
    if not dst.is_file():
        part = dst.with_suffix(dst.suffix + ".part")
        urlretrieve(url, part)
        part.replace(dst)
    return dst


def add_timers(model, log):
    """Smoke only: per-epoch train seconds (batches) and val seconds (validation + saving), for the estimate."""
    t = {}
    model.add_callback("on_train_epoch_start", lambda tr: t.update(start=time.perf_counter()))
    model.add_callback("on_train_epoch_end", lambda tr: t.update(train_end=time.perf_counter()))
    model.add_callback("on_fit_epoch_end", lambda tr: log.append(
        {"epoch": tr.epoch, "train_s": t["train_end"] - t["start"], "val_s": time.perf_counter() - t["train_end"],
         "train_images": len(tr.train_loader.dataset)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="rq2_data.zip packed on the Mac (scripts/pack_colab.py)")
    ap.add_argument("--arch", default="yolo", choices=sorted(ARCH), help="yolo = YOLO11n (default), rtdetr = RT-DETR-l")
    ap.add_argument("--work", default="work", help="folder for the extracted data and the COCO weights")
    ap.add_argument("--runs", default="runs", help="folder for the run directories")
    ap.add_argument("--variants", nargs="+", default=None, help="default: A_full (yolo); A_full D A_low C_low (rtdetr)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: 0 (yolo); 0 1 2 (rtdetr)")
    ap.add_argument("--tag", default=None, help="suffix of the run names; default _pc (yolo), none (rtdetr)")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 5%% (yolo) / 10%% (rtdetr) of the data, *_smoke")
    ap.add_argument("--device", default="0", help="0 = first CUDA GPU; cpu or mps only for a smoke test of the code")
    a = ap.parse_args()
    arch = ARCH[a.arch]
    variants = a.variants or arch["variants"]
    seeds = a.seeds if a.seeds is not None else arch["seeds"]

    import torch
    import ultralytics
    from ultralytics import RTDETR, YOLO
    from ultralytics.utils.torch_utils import strip_optimizer

    Model = RTDETR if a.arch == "rtdetr" else YOLO
    assert ultralytics.__version__ == "8.4.190", f"need ultralytics 8.4.190, found {ultralytics.__version__}"
    device = int(a.device) if a.device.isdigit() else a.device
    if device not in ("cpu", "mps"):
        assert torch.cuda.is_available(), "CUDA is not available: install the CUDA build of torch (see README)"
    env = {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
           "python": platform.python_version(), "os": platform.platform()}
    print(env)

    work, runs = Path(a.work).resolve(), Path(a.runs).resolve()
    work.mkdir(parents=True, exist_ok=True)
    lock = hold_lock(work)  # noqa: F841 (held until exit)
    runs.mkdir(parents=True, exist_ok=True)
    zp = Path(a.zip).resolve()
    sha = sha256(zp)
    data = work / "rq2_data"
    marker = data / ".zip_sha256"
    if not marker.exists() or marker.read_text() != sha:
        shutil.rmtree(data, ignore_errors=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(work)
        marker.write_text(sha)
    info = json.loads((data / "variants.json").read_text())
    missing = [v for v in variants if v not in info]
    assert not missing, f"variants not in the zip: {missing}; available: {sorted(info)}"
    weights = fetch(arch["url"], work / arch["weights"])
    weights_sha = sha256(weights)
    if arch["sha256"] and weights_sha != arch["sha256"]:
        weights.unlink()
        raise SystemExit(f"STOP: {weights.name} has sha256 {weights_sha}, expected {arch['sha256']}. "
                         "The broken file was deleted; run the same command again to download it anew.")

    settings, tag = dict(arch["settings"]), arch["tag"] if a.tag is None else a.tag
    if a.smoke:
        settings.update(arch["smoke"])
        tag += "_smoke"

    def data_yaml(variant):
        y = data / f"{variant}.yaml"
        y.write_text(f"path: {data.as_posix()}\ntrain: {variant}.txt\nval: real/images/val\ntest: real/images/test\n"
                     "names:\n  0: Glioma\n  1: Meningioma\n  2: Pituitary\n")
        return y

    def resumable(p):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return ck.get("optimizer") is not None and ck.get("epoch", -1) >= 0

    done_runs, timing = [], []
    for seed in seeds:
        for variant in variants:
            name = f"{arch['prefix']}{variant}_s{seed}{tag}"
            run_dir = runs / name
            done = run_dir / "done.json"
            if done.exists():
                print("skip (done):", name)
                done_runs.append(run_dir)
                continue
            last = run_dir / "weights" / "last.pt"
            t0 = time.time()
            model = None
            if last.exists() and resumable(last):
                print("resume:", name)
                model = Model(str(last))
                model.train(resume=True)
            elif not last.exists():
                shutil.rmtree(run_dir, ignore_errors=True)
                print("train:", name)
                model = Model(str(weights))
                if a.smoke:
                    add_timers(model, timing)
                model.train(data=str(data_yaml(variant)), device=device, project=str(runs), name=name,
                            exist_ok=False, seed=seed, **settings)
            trainer = getattr(model, "trainer", None)
            r = Model(str(run_dir / "weights" / "best.pt")).val(
                data=str(data_yaml(variant)), split="val", device=device, plots=False, project=str(run_dir),
                name="val_best", exist_ok=True, imgsz=settings["imgsz"], **VAL)
            done.write_text(json.dumps({
                "run": name, "arch": a.arch, "variant": variant, "seed": seed, "variant_info": info[variant],
                "val_all": {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map)},
                "val_glioma": {"AP50": float(r.box.ap50[0]), "AP50-95": float(r.box.ap[0])},
                "minutes_this_session": round((time.time() - t0) / 60, 1), "settings": settings, "env": env,
                "pretrained": {"file": weights.name, "url": arch["url"], "sha256": weights_sha},
                "batch_final": getattr(trainer, "batch_size", None),  # < settings batch if ultralytics hit OOM
                "nan_recovery_attempts": getattr(trainer, "nan_recovery_attempts", None),
                "peak_gpu_memory_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else None,
                "data_zip_sha256": sha, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                indent=1))
            print(name, json.loads(done.read_text())["val_glioma"])
            bf = getattr(trainer, "batch_size", None)
            if bf is not None and bf != settings["batch"]:
                print(f"WARNING: {name} ran with batch {bf} instead of {settings['batch']} (GPU memory). Tell Claude.")
            done_runs.append(run_dir)

    if a.smoke and timing:
        ep = [x for x in timing if x["epoch"] > 0] or timing  # the first epoch includes start-up
        per_img = sum(x["train_s"] for x in ep) / sum(x["train_images"] for x in ep)
        val_s = sum(x["val_s"] for x in ep) / len(ep)
        full = arch["settings"]["epochs"]
        n_img = max(info[v]["train_images"] for v in arch["variants"])
        run_min = full * (per_img * n_img + val_s) / 60
        mem = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else float("nan")
        print(f"\nspeed {1 / per_img:.1f} img/s, val {val_s:.0f} s per epoch, peak GPU memory {mem:.1f} GB "
              f"-> one {full}-epoch run ~{run_min:.0f} min, {len(arch['variants']) * len(arch['seeds'])} runs "
              f"~{run_min * len(arch['variants']) * len(arch['seeds']) / 60:.1f} h")

    pack = work / f"{arch['zip']}_pack"
    shutil.rmtree(pack, ignore_errors=True)
    for run_dir in done_runs:
        dst = pack / run_dir.name
        (dst / "weights").mkdir(parents=True)
        for f in ("done.json", "args.yaml", "results.csv"):
            if (run_dir / f).exists():
                shutil.copy2(run_dir / f, dst / f)
        for w in sorted((run_dir / "weights").glob("*.pt")):
            if w.name != "last.pt":
                strip_optimizer(str(w), s=str(dst / "weights" / w.name))
    out = Path(f"{arch['zip']}_smoke.zip" if a.smoke else f"{arch['zip']}.zip").resolve()
    shutil.make_archive(str(out.with_suffix("")), "zip", root_dir=pack)
    print("->", out, f"{out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":  # required on Windows: dataloader workers re-import this file
    main()
