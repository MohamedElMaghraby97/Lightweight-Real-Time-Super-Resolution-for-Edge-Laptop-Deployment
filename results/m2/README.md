# M2 screening results (Student B)

All M2 screening runs are **finished**: P0, P1 and the P2 λg sweep at ×2, seeds 0–2 for P0/P1 at ×2, and P0/P1 at ×4. Every run is 20k steps on DIV2K 0001–0800. The best checkpoint was chosen by PSNR-Y on DIV2K 0801–0810.

## Results (validation PSNR-Y, dB)

| Model | ×2 seed 0 | ×2 seed 1 | ×2 seed 2 | ×2 mean | ×4 seed 0 |
|---|---|---|---|---|---|
| Bicubic | 33.97 | | | 33.97 | 29.08 |
| P0 plain | 36.10 | 36.11 | 36.13 | **36.11** | **30.15** |
| P1 rep → fold | 35.78 | 35.73 | 35.96 | 35.82 | 29.99 |
| P2 = P1 + Sobel, λg 0.01 | 35.78 | | | | |
| P2 = P1 + Sobel, λg 0.05 | 35.79 | | | | |

The per-run numbers are in [`summary.csv`](summary.csv).

- **Branches (RQ1):** P0 beats P1 on all 3 seeds (mean +0.29 dB) and at ×4 (+0.16 dB). At this size and training length, the training-time branches do not help.
- **Edge loss (RQ2):** neither λg value changes PSNR relative to P1.
- **Folding:** `best_folded.pt` matches `best.pt` to below 5×10⁻⁷ (max absolute difference, full image 0801, FP32) for P1 ×2 seeds 0 and 2, and for ×4.

These are validation numbers only. The test sets (Set5, Set14, B100, Urban100) have not been touched; they are for the shared evaluator.

## Files

Each run folder contains:

| File | Contents |
|---|---|
| `config.json` | Exact command-line arguments |
| `log.csv` | Loss, learning rate, timing and validation PSNR-Y every 1,000 steps |
| `curve.png` | Loss and validation curves |
| `best.pt` | Best checkpoint (training topology; P1/P2 still have their branches) |
| `best_folded.pt` | **Same weights, folded: use this one for evaluation and timing** |

`last.pt` (optimizer state for resuming) is not included.

## Loading a model

```python
import sys; sys.path.insert(0, "src")
from edgesr import load_checkpoint

model = load_checkpoint("results/m2/p0_x2_s0/best_folded.pt")  # eval mode, CPU
sr = model(lr)  # lr: 1×3×H×W float32 RGB in [0, 1] → 1×3×sH×sW, clipped to [0, 1]
```

## Reproducing

```bash
bash runs_m2.sh   # runs the same 10 configurations; seeds make them bit-reproducible on the same hardware
```
