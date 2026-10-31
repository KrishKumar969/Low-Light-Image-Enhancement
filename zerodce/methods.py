from typing import Callable

import torch

from .baselines import clahe, gamma_correction
from .model import load_model

METHODS = ["identity", "gamma", "clahe", "zerodce"]


def build_enhancer(method: str, weights: str | None = None, gamma: float = 2.2,
                   device: str = "cpu") -> Callable[[torch.Tensor], torch.Tensor]:
    """Returns a function mapping a CHW image in [0, 1] to an enhanced CHW image on the CPU."""
    if method == "identity":
        return lambda x: x
    if method == "gamma":
        return lambda x: gamma_correction(x, gamma)
    if method == "clahe":
        return clahe
    if method != "zerodce":
        raise ValueError(f"unknown method {method}")
    if not weights:
        raise ValueError("weights are required for the zerodce method")
    model = load_model(weights, map_location=device).to(device)

    @torch.no_grad()
    def run(x):
        return model(x.unsqueeze(0).to(device))[0][0].clamp(0, 1).cpu()

    return run
