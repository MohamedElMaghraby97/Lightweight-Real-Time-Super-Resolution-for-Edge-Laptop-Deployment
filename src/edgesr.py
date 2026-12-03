"""Budgeted EdgeSR (proposal §4): RGB LR -> stem -> B rep blocks -> head -> PixelShuffle, + bicubic skip.

I/O contract: NCHW float32 RGB in [0, 1]. Output is clipped to [0, 1] only in eval mode.
Checkpoint contract: {"state_dict": model.state_dict(), "config": dict(scale=, c=, b=, rep=, folded=)}.
"""
import torch
import torch.nn.functional as F
from torch import nn


class RepBlock(nn.Module):
    """Train: PReLU(3x3(F) + 1x1(F) + F). Deploy (after fold): PReLU(3x3'(F)). rep=False is the plain P0 block."""

    def __init__(self, c, rep=True):
        super().__init__()
        self.conv3 = nn.Conv2d(c, c, 3, padding=1)
        self.conv1 = nn.Conv2d(c, c, 1) if rep else None
        self.act = nn.PReLU(c)

    def forward(self, x):
        y = self.conv3(x)
        if self.conv1 is not None:
            y = y + self.conv1(x) + x
        return self.act(y)

    @torch.no_grad()
    def fold(self):
        """W = W3 + pad(W1) + I,  b = b3 + b1  (proposal eq. 6)."""
        if self.conv1 is None:
            return
        w = self.conv3.weight
        w[:, :, 1:2, 1:2] += self.conv1.weight
        i = torch.arange(w.shape[0])
        w[i, i, 1, 1] += 1
        self.conv3.bias += self.conv1.bias
        self.conv1 = None


class EdgeSR(nn.Module):
    def __init__(self, scale, c=24, b=4, rep=True):
        super().__init__()
        self.scale = scale
        self.stem = nn.Conv2d(3, c, 3, padding=1)
        self.act0 = nn.PReLU(c)
        self.blocks = nn.Sequential(*[RepBlock(c, rep) for _ in range(b)])
        self.head = nn.Conv2d(c, 3 * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x):
        f = self.blocks(self.act0(self.stem(x)))
        y = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False) + self.shuffle(self.head(f))
        return y if self.training else y.clamp(0, 1)

    def fold(self):
        """In-place: merge every RepBlock's branches into one 3x3 conv. Returns self."""
        for blk in self.blocks:
            blk.fold()
        return self


def load_checkpoint(path, device="cpu"):
    """Checkpoint contract -> eval-mode model. A folded model has the plain topology (no 1x1 branches)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = ck["config"]
    model = EdgeSR(cfg["scale"], cfg["c"], cfg["b"], rep=cfg["rep"] and not cfg["folded"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def conv_macs(model, h, w):
    """Convolution MACs for one 3xHxW LR input (proposal eq. 10: excludes bias, PReLU, shuffle, bicubic)."""
    total = 0

    def hook(m, _, out):
        nonlocal total
        total += m.weight.numel() * out.shape[-2] * out.shape[-1]

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    model(torch.zeros(1, 3, h, w))
    for x in hs:
        x.remove()
    return total
