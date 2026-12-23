import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from edgesr_gui import upscale  # noqa: E402
from edgesr import EdgeSR  # noqa: E402


def test_tiled_upscale_matches_whole_image():
    torch.manual_seed(0)
    for s in (2, 4):
        model = EdgeSR(s).fold().eval()
        x = torch.rand(1, 3, 37, 53)  # odd size: partial tiles on both edges
        assert torch.allclose(upscale(model, x, tile=16), model(x), atol=1e-5)

