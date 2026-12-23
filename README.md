# Budgeted EdgeSR

Lightweight real-time super-resolution (×2 / ×4) for a laptop CPU. Course project for CSE681 Digital Image Processing.

A tiny CNN (about 24k–32k parameters) is trained with extra linear branches, then **folded** into a plain stack of 3×3 convolutions for deployment. The folded network gives the same output (max error about 1e-6 in FP32) and runs faster on the CPU. Experiments measure whether each design choice is worth its cost under a fixed budget: ≤ 100k parameters and ≤ 15 GFLOPs at a 256×256 LR input.

![Re-parameterization: three training branches fold into one 3×3 conv](assets/reparam_folding.png)

## Model

```
LR RGB ─► 3×3 stem (3→24) + PReLU ─► 4 × RepBlock (24 ch) ─► 3×3 head (24→3s²) ─► PixelShuffle(s) ─┐
   └───────────────────────────── bicubic upscale ×s ──────────────────────────────────────────── + ─► HR
```

| | Training | Deployed (folded) |
|---|---|---|
| RepBlock | `PReLU(conv3×3(x) + conv1×1(x) + x)` | `PReLU(conv3×3'(x))` |
| Fold rule | | `W = W3 + pad(W1) + I`, `b = b3 + b1` |
| Params ×2 / ×4 | 26,628 / 34,440 | 24,228 / 32,040 |
| Conv GFLOPs @ 256×256 LR | | 3.14 / 4.16 |

I/O contract: `NCHW float32 RGB in [0, 1]`. A checkpoint is `{"state_dict", "config": {scale, c, b, rep, folded}}`.

## Repository layout

| Path | Contents |
|---|---|
| `src/edgesr.py` | `EdgeSR`, `RepBlock.fold()`, `load_checkpoint`, parameter/MAC counting |
| `src/data.py` | DIV2K patch dataset (cached `.npy`, seeded, 8 flips/rotations) and validation loader |
| `src/train.py` | Training: L1 + optional Sobel edge loss, PSNR-Y validation, resumable checkpoints |
| `app/edgesr_gui.py` | Desktop app (Tkinter): upscale an image and compare it with bicubic |
| `tests/` | Fold exactness, LR/HR alignment, deterministic resume, tiled inference |
| `notebooks/edgesr.ipynb` | Walkthrough of the whole pipeline: data → model → training → folding → deployment |
| `dataset/download.py` | Downloads DIV2K and the Set5 / Set14 / BSD100 / Urban100 HR images |
| `runs_m2.sh` | Queue of M2 screening runs (P0 / P1 / P2, extra seeds, ×4) |
| `assets/` | Figures |

Datasets, checkpoints and run logs are not stored in git.

## Setup

Requires Python 3.10+ and PyTorch 2.6+. A CUDA GPU is optional but makes training much faster.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
python dataset/download.py                      # several GB; prints "counts OK" when done
python -m pytest                                # 40 tests, about 3 minutes
```

## Training

```bash
# pilot: re-parameterized model (P1), ×2, 2k steps
python src/train.py --name p1_x2_pilot --scale 2 --steps 2000 --val-every 500

# all M2 screening runs (20k steps each)
bash runs_m2.sh
```

| Option | Meaning |
|---|---|
| `--scale 2\|4` | Upscaling factor |
| `--plain` | P0: plain 3×3 blocks, no training branches |
| `--lam 0.01` | Sobel edge-loss weight (P2) |
| `--c 24 --b 4` | Width and number of blocks |
| `--seed 0` | Random seed (results are bit-reproducible) |
| `--stop-at N` | Stop early; rerun the same command to resume |

Outputs:
- `runs/<name>/`: `config.json`, `log.csv`, `curve.png`
- `checkpoints/<name>/`: `best.pt`, `best_folded.pt`, `last.pt`

Rerunning a command after a crash resumes from `last.pt`.

## Inference

```python
import sys; sys.path.insert(0, "src")
from edgesr import load_checkpoint

model = load_checkpoint("checkpoints/p1_x2_s0/best_folded.pt")  # eval mode, CPU
sr = model(lr)  # lr: 1×3×H×W float32 RGB in [0, 1]  →  1×3×sH×sW
```

### Desktop app

```bash
.venv/Scripts/python app/edgesr_gui.py [image]
```

Open an image, choose ×2 or ×4, and press **Upscale**. A draggable divider compares bicubic with EdgeSR. The app loads the best checkpoint from `results/m2/` by default; any other run, or any `.pt` file via **Browse…**, can be chosen instead. It runs on the CPU in a background thread and reports the time in ms. **Save result…** writes the upscaled image.

![EdgeSR desktop app: bicubic (left) vs EdgeSR (right), Set14 monarch, ×2](assets/gui_monarch_x2.png)

Zoomed to 300 %: EdgeSR (right) keeps the sharp black-and-white wing edges that bicubic (left) blurs.

![Zoomed comparison in the app, Set14 monarch, ×2](assets/gui_monarch_x2_zoom.png)

### Bicubic vs EdgeSR on benchmark images

Crops from the standard SR benchmarks (Set5, Set14, Urban100). Each high-resolution image was bicubic-downscaled by the scale factor, then upscaled again with bicubic and with the best P0 checkpoint. PSNR-Y is for the whole image.

![Bicubic vs EdgeSR vs original on Set5 butterfly, Urban100 img_044 and Set14 zebra](assets/compare_benchmark.png)

| Image | Scale | Bicubic | EdgeSR | Gain |
|---|---|---|---|---|
| Set5 butterfly | ×2 | 27.75 dB | **32.69 dB** | +4.94 dB |
| Set14 monarch | ×2 | 33.26 dB | **37.76 dB** | +4.50 dB |
| Urban100 img_044 | ×4 | 27.13 dB | **30.05 dB** | +2.92 dB |
| Set14 zebra | ×4 | 24.35 dB | **26.11 dB** | +1.77 dB |

These are images where EdgeSR does well. Full-set averages come in M3.

## Experiments

| Run | Change | Question |
|---|---|---|
| P0 | Plain 3×3 network | Baseline without branches |
| P1 | Train with branches → fold | Do branches help at identical deployed cost? |
| P2 | P1 + Sobel edge loss (λg ∈ {0.01, 0.05}) | Does edge supervision help? |
| P3 (optional) | P1 without the bicubic skip | Quality and latency effect of the skip |

Data: DIV2K 0001–0800 for training and 0801–0900 for validation. Set5, Set14, B100 and Urban100 are used only for the final test.

## Status (M2 screening complete)

Validation PSNR-Y on DIV2K 0801–0810, 20k steps each:

| Model | ×2 seed 0 | ×2 seed 1 | ×2 seed 2 | ×2 mean | ×4 seed 0 |
|---|---|---|---|---|---|
| Bicubic | 33.97 | | | 33.97 | 29.08 |
| P0 (plain) | 36.10 | 36.11 | 36.13 | **36.11** | **30.15** |
| P1 (rep → fold) | 35.78 | 35.73 | 35.96 | 35.82 | 29.99 |
| P2 (P1 + Sobel, λg = 0.01) | 35.78 | | | | |
| P2 (P1 + Sobel, λg = 0.05) | 35.79 | | | | |

- Both models beat bicubic by about 2.1 dB at ×2 and 1.0 dB at ×4.
- **RQ1 (branches):** the plain P0 beats P1 on all 3 seeds (mean +0.29 dB) and at ×4 (+0.16 dB). At this size and training length, the training branches do not help. This agrees with ECBSR's ablation, where a RepVGG-like block gave only +0.02 dB.
- **RQ2 (edge loss):** λg = 0.01 and 0.05 both match P1 (35.78–35.79 dB): no gain, no loss.
- **Folding stays exact on the trained models:** the max difference between `best.pt` and `best_folded.pt` is below 5×10⁻⁷ on a full validation image, at ×2 and ×4.

Single-thread CPU (i7-10750H), ×2 at 256×256 LR: the folded model takes 60 ms median vs 82 ms for the branched form (−27%). The 33.3 ms (30 FPS) target is not met yet.

All logs, curves and checkpoints (`best.pt`, `best_folded.pt`) for these runs are in [`results/m2/`](results/m2/), with a per-run [`summary.csv`](results/m2/summary.csv).

Next (M3): final evaluation on the four test sets with frozen checkpoints, the width × depth ablation, and speed work (a nearest-neighbour skip, fewer channels).

## Team

| Student | Role |
|---|---|
| A: Mohamed Mahmoud Mohamed Saad | Data preparation, bicubic and FSRCNN baselines |
| B: Mohamed Mostafa Mahmoud | Proposed model, re-parameterization, training, runs P0–P3 |
| C: Bavly Ehab William | Metrics (PSNR/SSIM), CPU timing, final evaluation |

## Acknowledgements

The re-parameterization idea is adapted from ECBSR (Zhang, Zeng & Zhang, ACM MM 2021). The data is DIV2K (Agustsson & Timofte, CVPRW 2017), which is licensed for academic research only.
