"""Train Budgeted EdgeSR.

Example (pilot, run P1 at x2):
    python src/train.py --name p1_x2_pilot --scale 2 --steps 2000 --val-every 500
Run the same command again after a crash: it resumes from checkpoints/<name>/last.pt.

Outputs: runs/<name>/{config.json, log.csv, curve.png}
         checkpoints/<name>/{best.pt, best_folded.pt, last.pt}   (best = highest validation PSNR-Y)
"""
import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS; set before CUDA starts
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # loader workers need no BLAS threads; 12 per worker exhausted RAM on Windows
import torch
import torch.nn.functional as F

from data import PatchDataset, div2k_pairs, load_val
from edgesr import EdgeSR

ROOT = Path(__file__).resolve().parent.parent
SOBEL = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8  # proposal eq. 8: normalized by 8


def edge_loss(sr, hr):
    """Proposal eq. 8: mean over x, y of L1 between Sobel gradients (per channel) of SR and HR."""
    k = torch.stack([SOBEL, SOBEL.T])[:, None].repeat(3, 1, 1, 1).to(sr)  # 6 depthwise filters: (gx, gy) x RGB
    grad = lambda t: F.conv2d(t, k, groups=3)  # no padding: replicate-pad has no deterministic CUDA backward
    return (grad(sr) - grad(hr)).abs().mean()


def y_psnr(sr, hr, s):
    """PSNR on the Y channel (BT.601), s-pixel border cropped, float path without 8-bit rounding (proposal 5.4)."""
    w = torch.tensor([65.481, 128.553, 24.966], device=sr.device).view(1, 3, 1, 1)
    sr = sr.clamp(0, 1)
    d = ((sr - hr) * w).sum(1)[..., s:-s, s:-s]  # Y difference in 0..255 levels
    mse = d.pow(2).mean().item()
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


@torch.no_grad()
def validate(model, vals, s, dev):
    model.eval()
    psnr = sum(y_psnr(model(lr.to(dev)), hr.to(dev), s) for lr, hr in vals) / len(vals)
    model.train()
    return psnr


def ids(text):
    a, b = map(int, text.split("-"))
    return range(a, b + 1)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--scale", type=int, choices=[2, 4], default=2)
    p.add_argument("--c", type=int, default=24, help="width")
    p.add_argument("--b", type=int, default=4, help="number of blocks")
    p.add_argument("--plain", action="store_true", help="P0: no 1x1/identity branches")
    p.add_argument("--lam", type=float, default=0.0, help="Sobel edge-loss weight (P2)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--train-ids", type=ids, default=ids("1-800"))
    p.add_argument("--val-ids", type=ids, default=ids("801-810"))
    p.add_argument("--workers", type=int, default=2, help="data-loading processes (2 is safe with 16 GB RAM; 4 ran out of memory alongside other apps)")
    p.add_argument("--stop-at", type=int, default=None, help="stop early (resume later with the same command)")
    p.add_argument("--out", type=Path, default=ROOT)
    return p.parse_args(argv)


def train(argv):
    a = parse(argv)
    run_dir, ck_dir = a.out / "runs" / a.name, a.out / "checkpoints" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)

    model = EdgeSR(a.scale, a.c, a.b, rep=not a.plain).to(dev).train()
    opt = torch.optim.Adam(model.parameters(), a.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=1e-6)
    config = dict(scale=a.scale, c=a.c, b=a.b, rep=not a.plain, folded=False)
    start, best = 0, -math.inf
    if (ck_dir / "last.pt").exists():
        ck = torch.load(ck_dir / "last.pt", map_location=dev, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck["best"]
        print(f"resuming {a.name} from step {start}")
    else:
        (run_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
        with open(run_dir / "log.csv", "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "lr", "data_ms", "gpu_ms", "val_psnr_y"])

    ds = PatchDataset(div2k_pairs("train" if a.train_ids[0] <= 800 else "valid", a.scale, a.train_ids),
                      a.scale, a.patch, length=a.steps * a.batch, seed=a.seed)
    # Batch i is always samples [i*batch, (i+1)*batch), so resuming continues with exactly the same data.
    loader = torch.utils.data.DataLoader(ds, a.batch, sampler=range(start * a.batch, a.steps * a.batch), num_workers=a.workers)
    vals = load_val(a.scale, a.val_ids)
    end = min(a.steps, a.stop_at or a.steps)
    sum_loss = data_t = gpu_t = 0.0
    n = 0
    t = time.perf_counter()
    for step, (lr, hr) in enumerate(loader, start + 1):
        lr, hr = lr.to(dev), hr.to(dev)
        t1 = time.perf_counter()
        sr = model(lr)
        loss = (sr - hr).abs().mean() + (a.lam * edge_loss(sr, hr) if a.lam else 0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        sum_loss += loss.item()  # .item() also waits for the GPU, so gpu_ms is real
        t2 = time.perf_counter()
        data_t, gpu_t, t, n = data_t + t1 - t, gpu_t + t2 - t1, t2, n + 1

        if step % a.log_every == 0 or step == end:
            psnr = ""
            if step % a.val_every == 0 or step == a.steps:
                psnr = validate(model, vals, a.scale, dev)
                if psnr > best:
                    best = psnr
                    torch.save({"state_dict": model.state_dict(), "config": config}, ck_dir / "best.pt")
                    folded = copy.deepcopy(model).fold()
                    torch.save({"state_dict": folded.state_dict(), "config": {**config, "folded": config["rep"]}}, ck_dir / "best_folded.pt")
            with open(run_dir / "log.csv", "a", newline="") as f:
                csv.writer(f).writerow([step, f"{sum_loss / n:.6f}", f"{sched.get_last_lr()[0]:.3e}",
                                        f"{data_t / n * 1000:.1f}", f"{gpu_t / n * 1000:.1f}", f"{psnr:.3f}" if psnr != "" else ""])
            print(f"step {step}/{a.steps}  loss {sum_loss / n:.4f}  data {data_t / n * 1000:.1f} ms  gpu {gpu_t / n * 1000:.1f} ms"
                  + (f"  val PSNR-Y {psnr:.2f} dB" if psnr != "" else ""), flush=True)
            sum_loss = data_t = gpu_t = 0.0
            n = 0
            torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "best": best, "config": config}, ck_dir / "last.pt")
            t = time.perf_counter()  # don't count validation/saving as data time
        if step == end:
            break
    plot(run_dir)
    return model


def plot(run_dir):
    from matplotlib.figure import Figure  # not pyplot: never changes the caller's (e.g. Jupyter's) backend

    rows = list(csv.DictReader(open(run_dir / "log.csv")))
    fig = Figure(figsize=(10, 3.5), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot([int(r["step"]) for r in rows], [float(r["loss"]) for r in rows])
    ax1.set(xlabel="step", ylabel="training loss", title="Loss")
    v = [r for r in rows if r["val_psnr_y"]]
    ax2.plot([int(r["step"]) for r in v], [float(r["val_psnr_y"]) for r in v], "o-")
    ax2.set(xlabel="step", ylabel="PSNR-Y (dB)", title="Validation")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.savefig(run_dir / "curve.png", dpi=120)


if __name__ == "__main__":
    train(sys.argv[1:])
