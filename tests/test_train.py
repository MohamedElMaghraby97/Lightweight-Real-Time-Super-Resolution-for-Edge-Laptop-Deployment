import csv
import math

import pytest
import torch

from data import DATA, div2k_pairs
from edgesr import EdgeSR, load_checkpoint
from train import edge_loss, train, y_psnr

pytestmark = pytest.mark.skipif(not (DATA / "DIV2K/DIV2K_valid_HR").is_dir(), reason="DIV2K not downloaded")


def run(tmp, name, *extra):
    # Train on 3 validation images so the test needs no extra cache; validate on 1.
    return train(["--name", name, "--out", str(tmp), "--scale", "2", "--train-ids", "801-803", "--val-ids", "804-804",
                  "--batch", "4", "--val-every", "20", "--log-every", "10", "--workers", "0", *extra])


def weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def test_y_psnr():
    hr = torch.full((1, 3, 8, 8), 100 / 255)
    assert math.isinf(y_psnr(hr, hr, 2))
    # +2/255 on every RGB channel -> Y moves by 2 * (65.481 + 128.553 + 24.966) / 255 levels
    expected = 20 * math.log10(255 / (2 * 219 / 255))
    assert y_psnr(hr + 2 / 255, hr, 2) == pytest.approx(expected, abs=1e-3)


def test_edge_loss_zero_for_same_image_positive_otherwise():
    x = torch.rand(2, 3, 16, 16)
    assert edge_loss(x, x).item() == 0
    assert edge_loss(x, torch.rand(2, 3, 16, 16)).item() > 0


def test_training_reduces_loss_and_writes_outputs(tmp_path):
    run(tmp_path, "a", "--steps", "60", "--lr", "2e-3")
    rows = list(csv.DictReader(open(tmp_path / "runs/a/log.csv")))
    assert float(rows[-1]["loss"]) < float(rows[0]["loss"])
    assert any(r["val_psnr_y"] for r in rows)
    for f in ("checkpoints/a/best.pt", "checkpoints/a/best_folded.pt", "checkpoints/a/last.pt", "runs/a/curve.png"):
        assert (tmp_path / f).exists(), f


def test_checkpoints_reload_and_folded_matches(tmp_path):
    run(tmp_path, "b", "--steps", "20")
    best = load_checkpoint(tmp_path / "checkpoints/b/best.pt")
    folded = load_checkpoint(tmp_path / "checkpoints/b/best_folded.pt")
    assert not any(blk.conv1 is not None for blk in folded.blocks)  # really the deployed topology
    x = torch.rand(1, 3, 40, 52)
    with torch.no_grad():
        assert (best(x) - folded(x)).abs().max().item() < 1e-5


def test_same_seed_is_bit_identical(tmp_path):
    a = run(tmp_path, "s1", "--steps", "20")
    b = run(tmp_path, "s2", "--steps", "20")
    assert all(torch.equal(v, weights(b)[k]) for k, v in weights(a).items())


def test_resume_equals_uninterrupted(tmp_path):
    full = run(tmp_path, "full", "--steps", "40")
    run(tmp_path, "cut", "--steps", "40", "--stop-at", "20")  # simulated crash at step 20
    resumed = run(tmp_path, "cut", "--steps", "40")  # same command again -> resumes from last.pt
    assert all(torch.equal(v, weights(resumed)[k]) for k, v in weights(full).items())


def test_load_checkpoint_builds_model_from_config(tmp_path):
    torch.save({"state_dict": EdgeSR(4).state_dict(), "config": dict(scale=4, c=24, b=4, rep=True, folded=False)}, tmp_path / "m.pt")
    assert load_checkpoint(tmp_path / "m.pt").scale == 4
