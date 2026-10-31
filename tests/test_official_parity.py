"""Checks against the authors' own files. Needs: git clone https://github.com/Li-Chongyi/Zero-DCE third_party/Zero-DCE"""
import importlib.util
from pathlib import Path

import pytest
import torch

from zerodce import ZeroDCELoss, load_model
from zerodce.data import list_images, load_image

OFFICIAL = Path(__file__).resolve().parents[1] / "third_party" / "Zero-DCE" / "Zero-DCE_code"
pytestmark = pytest.mark.skipif(not OFFICIAL.exists(), reason="official Zero-DCE repo not cloned")


def import_official(name):
    spec = importlib.util.spec_from_file_location(f"official_{name}", OFFICIAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def official_net():
    net = import_official("model").enhance_net_nopool()
    net.load_state_dict(torch.load(OFFICIAL / "snapshots" / "Epoch99.pth", map_location="cpu", weights_only=True))
    return net.eval()


@pytest.fixture(scope="module")
def test_images():
    return list_images(OFFICIAL / "data" / "test_data")[:4]


def test_official_weights_give_identical_outputs(official_net, test_images):
    ours = load_model(OFFICIAL / "snapshots" / "Epoch99.pth")
    with torch.no_grad():
        for path in test_images:
            x = load_image(path, size=256).unsqueeze(0)
            our_out, our_A = ours(x)
            _, ref_out, ref_A = official_net(x)
            assert torch.allclose(our_out, ref_out, atol=1e-5), path.name
            assert torch.allclose(our_A, ref_A, atol=1e-6), path.name


def test_losses_match_official_training_script(official_net, test_images, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    Myloss = import_official("Myloss")
    low = torch.stack([load_image(p, size=256) for p in test_images])
    with torch.no_grad():
        _, enhanced, A = official_net(low)

    # Weights and call order as in lowlight_train.py.
    official = {
        "tv": 200 * Myloss.L_TV()(A),
        "spa": torch.mean(Myloss.L_spa()(enhanced, low)),
        "col": 5 * torch.mean(Myloss.L_color()(enhanced)),
        "exp": 10 * torch.mean(Myloss.L_exp(16, 0.6)(enhanced)),
    }
    _, ours = ZeroDCELoss()(low, enhanced, A)
    for k, v in official.items():
        assert ours[k] == pytest.approx(v.item(), rel=1e-4, abs=1e-7), k
