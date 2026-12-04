"""CUT translator "synthetic glioma MRI -> look of real glioma MRI" (unpaired), exploratory ablation 01.12.2026.

    python cut_translate.py --zip rq2_data.zip --inputs cut_inputs.zip --smoke              # ~2-5 min: code + ETA
    python cut_translate.py --zip rq2_data.zip --inputs cut_inputs.zip                      # run 1 (done 01.12)
    python cut_translate.py --zip rq2_data.zip --inputs cut_inputs.zip --official --smoke   # check of run 2
    python cut_translate.py --zip rq2_data.zip --inputs cut_inputs.zip --official           # run 2 (02.12)

Question: does the S-test stop flattering models (gap, residual of D) when the twins get the low-level look of
real images while their content (tumour, boxes) stays? Pairs twin -> reference cannot be used: a twin is not
pixel-aligned to its reference (median SSIM 0.38-0.41, tumour elsewhere), so the translator is unpaired.

Method: CUT (Park et al., ECCV 2020), --CUT_mode CUT: ResNet-9 generator, PatchGAN discriminator (3 layers), LSGAN,
PatchNCE on encoder layers 0,4,8,12,16 with 256 patches, tau 0.07, lambda_GAN = lambda_NCE = 1, identity NCE on real
images, Adam 2e-4 (0.5, 0.999), lr constant for n_epochs, then linear decay over n_epochs_decay, batch 1, xavier init
gain 0.02 (checked against the official code and the paper on 01.12: reports/cut_fidelity_2026-12-01.md).
  run 1 (default): the official code with --no_antialias --no_antialias_up and 100 + 100 epochs. Without antialias
      the layer numbers 0,4,8,12,16 are NOT the paper's layers (they hit the 3rd and 7th resblock).
  run 2 (--official): the official defaults: antialiased Downsample/Upsample in G and D (code copied from the
      official models/networks.py), so 0,4,8,12,16 are the paper's layers, and 200 + 200 epochs.
Deliberate differences in both runs: one channel (grayscale); random 256x256 crops of the native 512x512 images
(no resize: the fingerprint is texture at native scale); the full 512x512 image at inference.

Domains, training data only (nothing from val/test is used to fit the translator):
    A = labeled synthetic gliomas of the train sets (rq2_data/syn/images/train_full + train_low; OpenAI generator)
    B = real training images with a glioma box (rq2_data/real/images/train, class 0 in the label)
The translator that is used is the one after the last epoch (fixed before training: no checkpoint is chosen by
looking at the test twins).

Translated with the final generator, saved as JPEG quality 95 like the dataset images, same 512x512 geometry
(boxes stay valid if the content is kept; that is checked on the Mac):
    s_test, s_test_gemini   twins of the two S-tests (cut_inputs.zip)
    s_test_neg_gl           synthetic tumour-free twins N1 (hallucination probe: does the translator add tumours?)
    train_full, train_low   the domain-A images themselves (for a possible later training on translated synthetic)
    real_test_gl            real test gliomas (sanity: on real images the generator should be close to identity)

Output next to this script: cut_results.zip (run 1), cut_results_official.zip (run 2), *_smoke.zip for checks;
inside cut_out/<set>/*.jpg, translate.json (sha256 of every input and output), and from the run folder
config.json, env.json, losses.csv, samples/*.jpg (fixed train images every 10 / 20 epochs) and G_final.pt (fp16
state dict). Work folders: work/cut_run[_official], work/cut_out[_official]. Evaluation stays on the Mac.
"""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

CFG = dict(crop=256, ngf=64, ndf=64, n_blocks=9, nce_layers=[0, 4, 8, 12, 16], num_patches=256, nce_T=0.07,
           netF_nc=256, lambda_GAN=1.0, lambda_NCE=1.0, nce_idt=True, lr=2e-4, beta1=0.5, beta2=0.999,
           init_gain=0.02, n_epochs=100, n_epochs_decay=100, flip=True, seed=0, sample_every=10,
           snapshot_epochs=[50, 100, 150], jpeg_quality=95, antialias=False)
# --official (02.12.2026): the defaults of the official code (taesungp/contrastive-unpaired-translation, master):
# antialiased down/upsampling in G and D (Downsample/Upsample blocks copied from models/networks.py), so the default
# nce_layers 0,4,8,12,16 are the layers of the paper (pixels, 1st and 2nd downsampling conv, 1st and 5th resblock),
# and 200 + 200 epochs ("trained up to 400 epochs", paper app. C.1). Still deliberate: 1 channel, native-scale crops.
OFFICIAL = dict(antialias=True, n_epochs=200, n_epochs_decay=200, sample_every=20, snapshot_epochs=[100, 200, 300])
INPUT_SETS = ("s_test", "s_test_gemini", "s_test_neg_gl")
HERE = Path(__file__).resolve().parent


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


# ---------------------------------------------------------------------------------------------- data
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_gray(p):
    im = Image.open(p).convert("L")
    assert im.size == (512, 512), f"{p}: expected 512x512, got {im.size}"
    return np.asarray(im, dtype=np.uint8)


def extract(zp, work, name):
    """Extract a zip once into work/ (again if the zip changed); returns the zip's sha256."""
    zp = Path(zp).resolve()
    sha = sha256(zp)
    marker = work / f".{name}_sha256"
    if not marker.exists() or marker.read_text() != sha:
        shutil.rmtree(work / name, ignore_errors=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(work)
        marker.write_text(sha)
    assert (work / name).is_dir(), f"{zp} has no folder {name}/"
    return sha


def has_glioma(label):
    return label.exists() and any(l.split()[0] == "0" for l in label.read_text().splitlines() if l.strip())


def domain_files(data):
    a = sorted((data / "syn" / "images" / "train_full").glob("*.jpg")) + \
        sorted((data / "syn" / "images" / "train_low").glob("*.jpg"))
    b = [p for p in sorted((data / "real" / "images" / "train").glob("*.jpg"))
         if has_glioma(data / "real" / "labels" / "train" / (p.stem + ".txt"))]
    return a, b


# ---------------------------------------------------------------------------------------------- networks
def build(torch, nn, F, cfg):
    class ResBlock(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.b = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(True),
                                   nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))

        def forward(self, x):
            return x + self.b(x)

    def get_filter(filt_size):  # official get_filter
        a = np.array({1: [1.], 2: [1., 1.], 3: [1., 2., 1.], 4: [1., 3., 3., 1.]}[filt_size])
        filt = torch.Tensor(a[:, None] * a[None, :])
        return filt / torch.sum(filt)

    class Downsample(nn.Module):  # official Downsample (pad 'reflect', filt_size 3, stride 2, pad_off 0)
        def __init__(self, channels, filt_size=3, stride=2):
            super().__init__()
            lo, hi = int(1. * (filt_size - 1) / 2), int(np.ceil(1. * (filt_size - 1) / 2))
            self.stride = stride
            self.register_buffer("filt", get_filter(filt_size)[None, None, :, :].repeat((channels, 1, 1, 1)))
            self.pad = nn.ReflectionPad2d([lo, hi, lo, hi])

        def forward(self, inp):
            return F.conv2d(self.pad(inp), self.filt, stride=self.stride, groups=inp.shape[1])

    class Upsample(nn.Module):  # official Upsample (pad 'repl', filt_size 4, stride 2)
        def __init__(self, channels, filt_size=4, stride=2):
            super().__init__()
            self.filt_odd = np.mod(filt_size, 2) == 1
            self.pad_size = int((filt_size - 1) / 2)
            self.stride = stride
            self.register_buffer("filt", (get_filter(filt_size) * (stride ** 2))[None, None, :, :].repeat((channels, 1, 1, 1)))
            self.pad = nn.ReplicationPad2d([1, 1, 1, 1])

        def forward(self, inp):
            ret = F.conv_transpose2d(self.pad(inp), self.filt, stride=self.stride, padding=1 + self.pad_size,
                                     groups=inp.shape[1])[:, :, 1:, 1:]
            return ret if self.filt_odd else ret[:, :, :-1, :-1]

    class Generator(nn.Module):
        def __init__(self, ngf, n_blocks, aa):
            super().__init__()
            m = [nn.ReflectionPad2d(3), nn.Conv2d(1, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
            for k in (1, 2):
                if aa:
                    m += [nn.Conv2d(ngf * k, ngf * k * 2, 3, stride=1, padding=1), nn.InstanceNorm2d(ngf * k * 2),
                          nn.ReLU(True), Downsample(ngf * k * 2)]
                else:
                    m += [nn.Conv2d(ngf * k, ngf * k * 2, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf * k * 2),
                          nn.ReLU(True)]
            m += [ResBlock(ngf * 4) for _ in range(n_blocks)]
            for k in (4, 2):
                if aa:
                    m += [Upsample(ngf * k), nn.Conv2d(ngf * k, ngf * k // 2, 3, stride=1, padding=1),
                          nn.InstanceNorm2d(ngf * k // 2), nn.ReLU(True)]
                else:
                    m += [nn.ConvTranspose2d(ngf * k, ngf * k // 2, 3, stride=2, padding=1, output_padding=1),
                          nn.InstanceNorm2d(ngf * k // 2), nn.ReLU(True)]
            m += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 1, 7), nn.Tanh()]
            self.model = nn.Sequential(*m)

        def forward(self, x, layers=None):
            if layers is None:
                return self.model(x)
            feats = []
            for i, layer in enumerate(self.model):
                x = layer(x)
                if i in layers:
                    feats.append(x)
                if i == layers[-1]:
                    break
            return feats

    def discriminator(ndf, aa):
        m = [nn.Conv2d(1, ndf, 4, 1, 1), nn.LeakyReLU(0.2, True), Downsample(ndf)] if aa else \
            [nn.Conv2d(1, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in (1, 2):
            prev, mult = mult, min(2 ** n, 8)
            if aa:
                m += [nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1), nn.InstanceNorm2d(ndf * mult),
                      nn.LeakyReLU(0.2, True), Downsample(ndf * mult)]
            else:
                m += [nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1), nn.InstanceNorm2d(ndf * mult),
                      nn.LeakyReLU(0.2, True)]
        prev, mult = mult, 8
        m += [nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1), nn.InstanceNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        m += [nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        return nn.Sequential(*m)

    class PatchSampleF(nn.Module):
        def __init__(self, nc, channels):
            super().__init__()
            self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(c, nc), nn.ReLU(), nn.Linear(nc, nc)) for c in channels)

        def forward(self, feats, num_patches, patch_ids=None):
            out, ids = [], []
            for i, f in enumerate(feats):
                b, c, h, w = f.shape
                flat = f.permute(0, 2, 3, 1).flatten(1, 2)
                pid = patch_ids[i] if patch_ids is not None else \
                    torch.randperm(h * w, device=f.device)[:min(num_patches, h * w)]
                x = self.mlps[i](flat[:, pid, :].flatten(0, 1))
                out.append(x / (x.norm(p=2, dim=1, keepdim=True) + 1e-7))
                ids.append(pid)
            return out, ids

    def init(net):
        for m in net.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight, gain=cfg["init_gain"])
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        return net

    aa = cfg.get("antialias", False)
    G = init(Generator(cfg["ngf"], cfg["n_blocks"], aa))
    D = init(discriminator(cfg["ndf"], aa))
    with torch.no_grad():
        chans = [f.shape[1] for f in G(torch.zeros(1, 1, 64, 64), cfg["nce_layers"])]
    Fn = init(PatchSampleF(cfg["netF_nc"], chans))
    return G, D, Fn


# ---------------------------------------------------------------------------------------------- train
def train(torch, nn, F, a, cfg, run, files_a, files_b, device):
    G, D, Fn = build(torch, nn, F, cfg)
    G, D, Fn = G.to(device), D.to(device), Fn.to(device)
    betas = (cfg["beta1"], cfg["beta2"])
    opt = {"G": torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=betas),
           "D": torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=betas),
           "F": torch.optim.Adam(Fn.parameters(), lr=cfg["lr"], betas=betas)}
    n_total = cfg["n_epochs"] + cfg["n_epochs_decay"]
    latest = run / "latest.pt"
    start = 0
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        assert ck["cfg"] == cfg, "config changed since the run started: delete the run folder to start over"
        for k, net in (("G", G), ("D", D), ("F", Fn)):
            net.load_state_dict(ck[k])
            opt[k].load_state_dict(ck["opt_" + k])
        start = ck["epoch"]
        print(f"resume after epoch {start}")
    if start >= n_total:
        return G

    imgs_a = np.stack([load_gray(p) for p in files_a])
    imgs_b = np.stack([load_gray(p) for p in files_b])
    na, nb, crop = len(imgs_a), len(imgs_b), cfg["crop"]
    iters = a.smoke_iters if a.smoke else max(na, nb)
    sample_a = [imgs_a[i] for i in np.linspace(0, na - 1, 6).astype(int)]
    sample_b = [imgs_b[i] for i in np.linspace(0, nb - 1, 2).astype(int)]
    mse = nn.MSELoss()
    layers, P, T = cfg["nce_layers"], cfg["num_patches"], cfg["nce_T"]

    def batch(imgs, rng, n):
        out = np.empty((n, 1, crop, crop), dtype=np.float32)
        for j in range(n):
            im = imgs[rng.integers(len(imgs))]
            y, x = rng.integers(0, 512 - crop + 1, size=2)
            c = im[y:y + crop, x:x + crop]
            if cfg["flip"] and rng.random() < 0.5:
                c = c[:, ::-1]
            out[j, 0] = c
        return torch.from_numpy(out / 127.5 - 1.0).to(device)

    def patch_nce(q, k):
        k = k.detach()
        l_pos = (q * k).sum(1, keepdim=True)
        qb, kb = q.view(1, -1, q.shape[1]), k.view(1, -1, k.shape[1])
        npt = qb.shape[1]
        l_neg = torch.bmm(qb, kb.transpose(2, 1))
        l_neg = l_neg.masked_fill(torch.eye(npt, device=q.device, dtype=torch.bool)[None], -10.0).view(-1, npt)
        logits = torch.cat([l_pos, l_neg], 1) / T
        return F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=q.device),
                               reduction="none")

    def nce(src, tgt):
        fq, fk = G(tgt, layers), G(src, layers)
        k_pool, ids = Fn(fk, P)
        q_pool, _ = Fn(fq, P, ids)
        return sum((patch_nce(q, k) * cfg["lambda_NCE"]).mean() for q, k in zip(q_pool, k_pool)) / len(layers)

    log = run / "losses.csv"
    if not log.exists():
        log.write_text("epoch,lr,D,G_GAN,NCE,NCE_Y,seconds,it_per_s\n")
    for epoch in range(start, n_total):
        lr = cfg["lr"] * (1.0 - max(0, epoch + 1 - cfg["n_epochs"]) / float(cfg["n_epochs_decay"] + 1))
        for o in opt.values():
            for g in o.param_groups:
                g["lr"] = lr
        rng = np.random.default_rng(cfg["seed"] * 100003 + epoch)
        torch.manual_seed(cfg["seed"] * 100003 + epoch)
        G.train(), D.train(), Fn.train()
        sums, t0 = np.zeros(4), time.time()
        for it in range(iters):
            real_a = batch(imgs_a, rng, 1)
            real_b = batch(imgs_b, rng, 1)
            real = torch.cat([real_a, real_b]) if cfg["nce_idt"] else real_a
            fake = G(real)
            fake_b = fake[:1]
            idt_b = fake[1:] if cfg["nce_idt"] else None
            # D step
            for p in D.parameters():
                p.requires_grad_(True)
            opt["D"].zero_grad(set_to_none=True)
            pf, pr = D(fake_b.detach()), D(real_b)
            loss_d = 0.5 * (mse(pf, torch.zeros_like(pf)) + mse(pr, torch.ones_like(pr)))
            loss_d.backward()
            opt["D"].step()
            # G + F step
            for p in D.parameters():
                p.requires_grad_(False)
            opt["G"].zero_grad(set_to_none=True)
            opt["F"].zero_grad(set_to_none=True)
            pf = D(fake_b)
            loss_gan = mse(pf, torch.ones_like(pf)) * cfg["lambda_GAN"]
            loss_nce = nce(real_a, fake_b)
            loss_nce_y = nce(real_b, idt_b) if cfg["nce_idt"] else torch.zeros((), device=device)
            loss_g = loss_gan + (0.5 * (loss_nce + loss_nce_y) if cfg["nce_idt"] else loss_nce)
            loss_g.backward()
            opt["G"].step()
            opt["F"].step()
            sums += [loss_d.item(), loss_gan.item(), loss_nce.item(), loss_nce_y.item()]
            if epoch == start and it == 49:
                rate = 50 / (time.time() - t0)
                full = a.full_epochs
                left = (full - (0 if a.smoke else epoch)) * max(na, nb) / rate / 3600
                print(f"speed {rate:.1f} it/s -> full training ({full} epochs x {max(na, nb)} it) "
                      f"{'would take' if a.smoke else 'left'} ~{left:.1f} h", flush=True)
        sec = time.time() - t0
        m = sums / iters
        with open(log, "a") as fh:
            fh.write(f"{epoch + 1},{lr:.6g},{m[0]:.4f},{m[1]:.4f},{m[2]:.4f},{m[3]:.4f},{sec:.0f},{iters / sec:.2f}\n")
        print(f"epoch {epoch + 1}/{n_total} lr {lr:.2e} D {m[0]:.3f} G_GAN {m[1]:.3f} NCE {m[2]:.3f} "
              f"NCE_Y {m[3]:.3f} {sec:.0f} s", flush=True)
        done = epoch + 1
        if done % cfg["sample_every"] == 0 or done == n_total or a.smoke:
            save_samples(torch, G, sample_a, sample_b, run / "samples" / f"epoch_{done:03d}.jpg", device)
        if done in cfg["snapshot_epochs"]:
            torch.save({k: v.half() for k, v in G.state_dict().items()}, run / f"G_epoch{done:03d}.pt")
        tmp = run / "latest.pt.tmp"
        torch.save({"cfg": cfg, "epoch": done, "G": G.state_dict(), "D": D.state_dict(), "F": Fn.state_dict(),
                    **{"opt_" + k: o.state_dict() for k, o in opt.items()}}, tmp)
        tmp.replace(latest)
    return G


# ---------------------------------------------------------------------------------------------- inference
def translate_array(torch, G, im, device):
    x = torch.from_numpy(im.astype(np.float32) / 127.5 - 1.0)[None, None].to(device)
    with torch.no_grad():
        y = G(x)[0, 0].float().cpu().numpy()
    return np.clip(np.rint((y + 1.0) * 127.5), 0, 255).astype(np.uint8)


def save_samples(torch, G, sample_a, sample_b, path, device):
    G.eval()
    rows = [np.concatenate([im, translate_array(torch, G, im, device)], 1) for im in sample_a + sample_b]
    G.train()
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = np.concatenate([np.concatenate(rows[i:i + 2], 1) for i in range(0, len(rows), 2)], 0)
    Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2), Image.LANCZOS).save(path, quality=90)


def translate_all(torch, G, sets, out, device, quality, limit=None):
    G.eval()
    report = {}
    for name, files in sets.items():
        files = files[:limit] if limit else files
        (out / name).mkdir(parents=True, exist_ok=True)
        rows, diffs = [], []
        for p in files:
            im = load_gray(p)
            y = translate_array(torch, G, im, device)
            dst = out / name / p.name
            Image.fromarray(y).save(dst, quality=quality)
            diffs.append(float(np.abs(y.astype(np.int16) - im).mean()))
            rows.append({"file": p.name, "input_sha256": sha256(p), "output_sha256": sha256(dst),
                         "mean_abs_diff": round(diffs[-1], 3)})
        report[name] = {"n": len(rows), "mean_abs_diff_median": float(np.median(diffs)) if diffs else None,
                        "files": rows}
        print(f"{name:14s} {len(rows):4d} images, median |output - input| = {report[name]['mean_abs_diff_median']:.2f}")
    return report


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="rq2_data.zip (the same file the YOLO runs use)")
    ap.add_argument("--inputs", required=True, help="cut_inputs.zip (twins of the S-tests, packed on the Mac)")
    ap.add_argument("--work", default="work", help="folder for extracted data and the run")
    ap.add_argument("--device", default="0", help="0 = first CUDA GPU; mps or cpu only for a smoke test")
    ap.add_argument("--smoke", action="store_true", help="2 short epochs, 3 images per set, separate folders")
    ap.add_argument("--smoke-iters", type=int, default=60)
    ap.add_argument("--official", action="store_true", help="official defaults: antialias, 200 + 200 epochs")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(f"cuda:{a.device}" if a.device.isdigit() else a.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA is not available: install the CUDA build of torch (see README)"
        torch.backends.cudnn.benchmark = True
    cfg = dict(CFG)
    if a.official:
        cfg.update(OFFICIAL)
    a.full_epochs = cfg["n_epochs"] + cfg["n_epochs_decay"]
    if a.smoke:
        cfg.update(n_epochs=1, n_epochs_decay=1, sample_every=1, snapshot_epochs=[])
    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
           "numpy": np.__version__, "pillow": Image.__version__, "python": platform.python_version(),
           "os": platform.platform(), "argv": sys.argv}
    print(env)

    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    lock = hold_lock(work)  # noqa: F841 (held until exit)
    data_sha = extract(a.zip, work, "rq2_data")
    inputs_sha = extract(a.inputs, work, "cut_inputs")
    data, inputs = work / "rq2_data", work / "cut_inputs"
    files_a, files_b = domain_files(data)
    print(f"domain A (synthetic train gliomas): {len(files_a)}, domain B (real train gliomas): {len(files_b)}")
    assert len(files_a) == 427 and len(files_b) == 245, "unexpected rq2_data.zip: need 245+182 synthetic, 245 real"
    expected = json.loads((inputs / "inputs.json").read_text())
    for s in INPUT_SETS:
        got = sorted(p.name for p in (inputs / s).glob("*.jpg"))
        assert got == sorted(expected[s]), f"cut_inputs.zip: set {s} does not match inputs.json"

    tag = ("_official" if a.official else "") + ("_smoke" if a.smoke else "")
    run = work / f"cut_run{tag}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    (run / "env.json").write_text(json.dumps(env, indent=1))
    t0 = time.time()
    G = train(torch, nn, F, a, cfg, run, files_a, files_b, device)
    minutes = round((time.time() - t0) / 60, 1)

    real_test = [p for p in sorted((data / "real" / "images" / "test").glob("*.jpg"))
                 if has_glioma(data / "real" / "labels" / "test" / (p.stem + ".txt"))]
    sets = {s: sorted((inputs / s).glob("*.jpg")) for s in INPUT_SETS}
    sets.update({"train_full": sorted((data / "syn" / "images" / "train_full").glob("*.jpg")),
                 "train_low": sorted((data / "syn" / "images" / "train_low").glob("*.jpg")),
                 "real_test_gl": real_test})
    out = work / f"cut_out{tag}"
    shutil.rmtree(out, ignore_errors=True)
    report = translate_all(torch, G, sets, out, device, cfg["jpeg_quality"], limit=3 if a.smoke else None)
    torch.save({k: v.half() for k, v in G.state_dict().items()}, run / "G_final.pt")
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cfg": cfg, "env": env,
            "rq2_data_zip_sha256": data_sha, "cut_inputs_zip_sha256": inputs_sha,
            "domain_a": [p.name for p in files_a], "domain_b": [p.name for p in files_b],
            "training_minutes_this_session": minutes, "smoke": a.smoke, "official": a.official, "sets": report}

    pack = work / "cut_pack"
    shutil.rmtree(pack, ignore_errors=True)
    shutil.copytree(out, pack / "cut_out")
    for f in ("config.json", "env.json", "losses.csv", "G_final.pt"):
        shutil.copy2(run / f, pack / f)
    shutil.copytree(run / "samples", pack / "samples")
    (pack / "translate.json").write_text(json.dumps(meta, indent=1))
    dst = HERE / f"cut_results{tag}.zip"
    shutil.make_archive(str(dst.with_suffix("")), "zip", root_dir=pack)
    print("->", dst, f"{dst.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
