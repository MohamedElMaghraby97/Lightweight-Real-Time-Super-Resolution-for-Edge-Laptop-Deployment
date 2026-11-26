import copy

import pytest
import torch

from edgesr import EdgeSR, conv_macs, n_params

# Numbers from the M1 proposal, Table 3 (C=24, B=4).
PROPOSAL = {2: (24_228, 1.571e9), 4: (32_040, 2.081e9)}


def randomize(model):
    """Non-trivial weights + biases so the fold check can't pass by accident (default init is near-identity)."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    return model


@pytest.mark.parametrize("s", [2, 4])
def test_output_is_s_times_input(s):
    y = EdgeSR(s)(torch.rand(1, 3, 17, 23))
    assert y.shape == (1, 3, 17 * s, 23 * s)


@pytest.mark.parametrize("s", [2, 4])
def test_deployed_params_match_proposal(s):
    assert n_params(EdgeSR(s).fold()) == PROPOSAL[s][0]


def test_plain_model_has_same_params_as_folded():
    assert n_params(EdgeSR(2, rep=False)) == n_params(EdgeSR(2).fold())


@pytest.mark.parametrize("s", [2, 4])
def test_conv_macs_match_proposal_and_fit_budget(s):
    macs = conv_macs(EdgeSR(s).fold(), 256, 256)
    assert macs == pytest.approx(PROPOSAL[s][1], rel=1e-3)
    assert 2 * macs <= 15e9  # 15 GFLOPs cap, 1 MAC = 2 FLOPs


@pytest.mark.parametrize("s", [2, 4])
@pytest.mark.parametrize("hw", [(1, 1), (8, 8), (17, 31), (64, 48)])
def test_folded_model_matches_training_model(s, hw):
    train = randomize(EdgeSR(s)).eval()
    deployed = copy.deepcopy(train).fold().eval()
    x = torch.rand(2, 3, *hw)
    with torch.no_grad():
        diff = (train(x) - deployed(x)).abs().max().item()
    assert diff < 1e-5


def test_fold_removes_branches():
    deployed = EdgeSR(2).fold()
    assert not any(m.kernel_size == (1, 1) for m in deployed.modules() if isinstance(m, torch.nn.Conv2d))


def test_eval_clips_but_train_does_not():
    m = EdgeSR(2)
    with torch.no_grad():
        m.head.bias.fill_(5.0)  # push output above 1
        x = torch.rand(1, 3, 8, 8)
        assert m.train()(x).max() > 1
        assert m.eval()(x).max() <= 1


def test_can_overfit_one_image():
    torch.manual_seed(0)
    hr = torch.rand(1, 3, 32, 32)
    lr = torch.nn.functional.interpolate(hr, scale_factor=0.5, mode="bicubic", antialias=True)
    m = EdgeSR(2)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for _ in range(200):
        loss = (m(lr) - hr).abs().mean()
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
