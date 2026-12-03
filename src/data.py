"""DIV2K data for training: random aligned LR/HR patches + a small full-image validation set.

Images are decoded once into uint8 .npy files (dataset/cache/, mirrors dataset/) and read memory-mapped,
so each step only touches the crop it needs instead of decoding a 2K PNG.
Sample k depends only on (seed, k): same seed -> same patches, whatever the number of DataLoader workers.
Tensors follow the I/O contract: CHW float32 RGB in [0, 1].
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "dataset"
DEFAULT_IDS = {"train": range(1, 801), "valid": range(801, 901)}


def div2k_pairs(split, scale, ids=None):
    """[(hr_png, lr_png)] using the official bicubic LR."""
    d = DATA / "DIV2K"
    return [(d / f"DIV2K_{split}_HR/{i:04d}.png", d / f"DIV2K_{split}_LR_bicubic/X{scale}/{i:04d}x{scale}.png")
            for i in (ids or DEFAULT_IDS[split])]


def to_tensor(a):
    """HWC uint8 -> CHW float32 in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float().div_(255)


class PatchDataset(torch.utils.data.Dataset):
    """length = steps * batch_size. Random image, random crop, random flip/rotation (8 cases), per sample."""

    def __init__(self, pairs, scale, patch=48, length=16 * 1000, seed=0, cache=DATA / "cache"):
        self.pairs, self.scale, self.patch, self.length, self.seed, self.cache = pairs, scale, patch, length, seed, Path(cache)
        self._mm = {}
        missing = [p for pair in pairs for p in pair if not self._npy(p).exists()]
        if missing:
            print(f"caching {len(missing)} images as .npy in {self.cache} (one-time)")
        for png in missing:
            out = self._npy(png)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                np.save(f, np.asarray(Image.open(png).convert("RGB")))
            tmp.replace(out)  # atomic: an interrupted run never leaves a half-written .npy

    def _npy(self, png):
        return self.cache / png.relative_to(DATA).with_suffix(".npy")

    def _load(self, png):
        if png not in self._mm:
            self._mm[png] = np.load(self._npy(png), mmap_mode="r")
        return self._mm[png]

    def __getstate__(self):  # DataLoader workers open their own memmaps instead of copying arrays
        return {**self.__dict__, "_mm": {}}

    def __len__(self):
        return self.length

    def __getitem__(self, k):
        rng = np.random.default_rng((self.seed, k))
        hr_png, lr_png = self.pairs[rng.integers(len(self.pairs))]
        lr_img, hr_img = self._load(lr_png), self._load(hr_png)
        p, s = self.patch, self.scale
        y, x = rng.integers(lr_img.shape[0] - p + 1), rng.integers(lr_img.shape[1] - p + 1)
        lr, hr = lr_img[y:y + p, x:x + p], hr_img[y * s:(y + p) * s, x * s:(x + p) * s]
        a = rng.integers(8)
        if a & 1:
            lr, hr = lr[:, ::-1], hr[:, ::-1]
        if a & 2:
            lr, hr = lr[::-1], hr[::-1]
        if a & 4:
            lr, hr = lr.transpose(1, 0, 2), hr.transpose(1, 0, 2)
        return to_tensor(lr), to_tensor(hr)


def load_val(scale, ids=range(801, 811)):
    """Fixed validation subset (DIV2K 0801-0810 by default) as full images: [(1x3xh x w LR, 1x3xHxW HR)]."""
    return [tuple(to_tensor(np.asarray(Image.open(p).convert("RGB")))[None] for p in (lr, hr))
            for hr, lr in div2k_pairs("valid", scale, ids)]
