import math

import pytest
import torch
import torch.nn.functional as F

from data import DATA, PatchDataset, div2k_pairs, load_val

pytestmark = pytest.mark.skipif(not (DATA / "DIV2K/DIV2K_valid_HR").is_dir(), reason="DIV2K not downloaded")
IDS = range(801, 804)  # 3 validation images keep the test cache small


@pytest.fixture(scope="module", params=[2, 4])
def ds(request, tmp_path_factory):
    s = request.param
    return PatchDataset(div2k_pairs("valid", s, IDS), s, length=64, seed=0, cache=tmp_path_factory.mktemp(f"cache{s}"))


def psnr(a, b):
    return 10 * math.log10(1 / F.mse_loss(a, b).item())


def test_shapes_dtype_range(ds):
    lr, hr = ds[0]
    s = ds.scale
    assert lr.shape == (3, 48, 48) and hr.shape == (3, 48 * s, 48 * s)
    assert lr.dtype == hr.dtype == torch.float32
    assert 0 <= lr.min() and lr.max() <= 1 and 0 <= hr.min() and hr.max() <= 1


def test_lr_and_hr_patches_are_aligned_after_augmentation(ds):
    """Bicubic-downscaling the HR patch must give back the LR patch (DIV2K LR = bicubic of HR; aligned patches score ~57 dB).
    64 samples cover all 8 flip/rotation cases. Measured: a one-pixel shift gives median 25-28 dB, but flat
    patches reach up to 45 dB -- hence the 50 dB threshold."""
    for k in range(len(ds)):
        lr, hr = ds[k]
        down = F.interpolate(hr[None], scale_factor=1 / ds.scale, mode="bicubic", antialias=True)[0].clamp(0, 1)
        assert psnr(down[:, 2:-2, 2:-2], lr[:, 2:-2, 2:-2]) > 50, f"sample {k} misaligned"


def test_same_seed_same_patches_different_seed_different(ds):
    other = PatchDataset(ds.pairs, ds.scale, length=64, seed=0, cache=ds.cache)
    assert all(torch.equal(ds[k][0], other[k][0]) for k in range(8))
    other.seed = 1
    assert not torch.equal(ds[0][0], other[0][0])


def test_dataloader_workers_do_not_change_batches(ds):
    """Reproducibility: each sample depends only on (seed, index), not on which worker made it."""
    single = list(torch.utils.data.DataLoader(ds, batch_size=16))
    multi = list(torch.utils.data.DataLoader(ds, batch_size=16, num_workers=2))
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(single, multi))


@pytest.mark.parametrize("s", [2, 4])
def test_val_images_are_full_and_s_times(s):
    pairs = load_val(s, range(801, 803))
    assert len(pairs) == 2
    for lr, hr in pairs:
        assert lr.dim() == 4 and hr.shape[-2:] == (lr.shape[-2] * s, lr.shape[-1] * s)
