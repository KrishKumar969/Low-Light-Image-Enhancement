import pytest
import torch
import torch.nn.functional as F

from zerodce import DCENet, ZeroDCELoss, load_model
from zerodce.losses import color_constancy_loss


def official_forward(net, x):
    """Forward pass transcribed from the official enhance_net_nopool."""
    x1 = F.relu(net.e_conv1(x))
    x2 = F.relu(net.e_conv2(x1))
    x3 = F.relu(net.e_conv3(x2))
    x4 = F.relu(net.e_conv4(x3))
    x5 = F.relu(net.e_conv5(torch.cat([x3, x4], 1)))
    x6 = F.relu(net.e_conv6(torch.cat([x2, x5], 1)))
    x_r = torch.tanh(net.e_conv7(torch.cat([x1, x6], 1)))
    for r in torch.split(x_r, 3, dim=1):
        x = x + r * (torch.pow(x, 2) - x)
    return x, x_r


def test_default_matches_paper_size_and_official_keys():
    net = DCENet()
    assert sum(p.numel() for p in net.parameters()) == 79_416
    assert sorted({k.split(".")[0] for k in net.state_dict()}) == [f"e_conv{i}" for i in range(1, 8)]


def test_forward_matches_official_code():
    torch.manual_seed(0)
    net = DCENet().eval()
    x = torch.rand(2, 3, 64, 48)
    ours, A = net(x)
    ref, ref_A = official_forward(net, x)
    assert torch.allclose(ours, ref) and torch.allclose(A, ref_A)


@pytest.mark.parametrize("channels,depth,n_iter", [(16, 5, 4), (32, 7, 8), (64, 9, 16), (8, 3, 1)])
def test_variants_shapes(channels, depth, n_iter):
    net = DCENet(channels, depth, n_iter)
    out, A = net(torch.rand(1, 3, 32, 32))
    assert out.shape == (1, 3, 32, 32) and A.shape == (1, 3 * n_iter, 32, 32)


def test_even_depth_rejected():
    with pytest.raises(ValueError):
        DCENet(depth=6)


def test_loss_backward_is_finite():
    torch.manual_seed(0)
    net = DCENet()
    low = torch.rand(2, 3, 64, 64) * 0.2
    out, A = net(low)
    loss, terms = ZeroDCELoss()(low, out, A)
    loss.backward()
    assert torch.isfinite(loss) and set(terms) == {"spa", "exp", "col", "tv"}
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_color_loss_grad_finite_on_gray_image():
    x = torch.full((1, 3, 8, 8), 0.3, requires_grad=True)
    color_constancy_loss(x).backward()
    assert torch.isfinite(x.grad).all()


def test_cached_dataset_returns_identical_tensors(tmp_path):
    import numpy as np
    from PIL import Image
    from zerodce.data import UnpairedImageFolder

    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)).save(tmp_path / f"{i}.png")
    plain, cached = UnpairedImageFolder(tmp_path, 32), UnpairedImageFolder(tmp_path, 32, cache=True)
    for i in range(3):
        assert plain[i].dtype == torch.float32 and plain[i].shape == (3, 32, 32)
        assert torch.equal(plain[i], cached[i])


def test_load_model_accepts_both_checkpoint_formats(tmp_path):
    net = DCENet(16, 5, 4)
    torch.save({"config": net.config(), "state_dict": net.state_dict()}, tmp_path / "ours.pt")
    assert load_model(tmp_path / "ours.pt").config() == {"channels": 16, "depth": 5, "n_iter": 4}

    official = DCENet()
    torch.save({f"module.{k}": v for k, v in official.state_dict().items()}, tmp_path / "official.pth")
    loaded = load_model(tmp_path / "official.pth")
    assert torch.equal(loaded.e_conv7.weight, official.e_conv7.weight)
