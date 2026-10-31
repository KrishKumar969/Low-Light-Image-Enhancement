from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def color_constancy_loss(enhanced: torch.Tensor) -> torch.Tensor:
    mean_rgb = enhanced.mean(dim=(2, 3))
    r, g, b = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
    d_rg, d_rb, d_gb = (r - g).pow(2), (r - b).pow(2), (g - b).pow(2)
    # Official code takes sqrt of the summed squares rather than the paper's plain sum.
    # The eps avoids a NaN gradient of sqrt at 0 when channel means are exactly equal (grayscale inputs).
    return torch.sqrt(d_rg.pow(2) + d_rb.pow(2) + d_gb.pow(2) + 1e-12).mean()


def exposure_loss(enhanced: torch.Tensor, patch_size: int = 16, well_exposed: float = 0.6) -> torch.Tensor:
    pooled = F.avg_pool2d(enhanced.mean(dim=1, keepdim=True), patch_size)
    return (pooled - well_exposed).pow(2).mean()


def illumination_smoothness_loss(A: torch.Tensor) -> torch.Tensor:
    b, _, h, w = A.shape
    h_tv = (A[:, :, 1:, :] - A[:, :, :-1, :]).pow(2).sum() / ((h - 1) * w)
    w_tv = (A[:, :, :, 1:] - A[:, :, :, :-1]).pow(2).sum() / (h * (w - 1))
    return 2 * (h_tv + w_tv) / b


class SpatialConsistencyLoss(nn.Module):
    def __init__(self, pool_size: int = 4):
        super().__init__()
        k = torch.zeros(4, 1, 3, 3)
        k[:, 0, 1, 1] = 1
        k[0, 0, 1, 0] = -1  # left
        k[1, 0, 1, 2] = -1  # right
        k[2, 0, 0, 1] = -1  # up
        k[3, 0, 2, 1] = -1  # down
        self.register_buffer("kernels", k)
        self.pool_size = pool_size

    def _neighbour_diffs(self, img: torch.Tensor) -> torch.Tensor:
        pooled = F.avg_pool2d(img.mean(dim=1, keepdim=True), self.pool_size)
        return F.conv2d(pooled, self.kernels, padding=1)

    def forward(self, original: torch.Tensor, enhanced: torch.Tensor) -> torch.Tensor:
        d = (self._neighbour_diffs(original) - self._neighbour_diffs(enhanced)).pow(2)
        return d.sum(dim=1).mean()


@dataclass
class LossWeights:
    # Official code values; the paper text states W_col=0.5, W_A=20 (see README).
    spa: float = 1.0
    exp: float = 10.0
    col: float = 5.0
    tv: float = 200.0


class ZeroDCELoss(nn.Module):
    def __init__(self, weights: LossWeights = LossWeights(), exp_patch: int = 16, exp_level: float = 0.6):
        super().__init__()
        self.w = weights
        self.spa = SpatialConsistencyLoss()
        self.exp_patch, self.exp_level = exp_patch, exp_level

    def forward(self, low: torch.Tensor, enhanced: torch.Tensor, A: torch.Tensor):
        terms = {
            "spa": self.w.spa * self.spa(low, enhanced),
            "exp": self.w.exp * exposure_loss(enhanced, self.exp_patch, self.exp_level),
            "col": self.w.col * color_constancy_loss(enhanced),
            "tv": self.w.tv * illumination_smoothness_loss(A),
        }
        return sum(terms.values()), {k: v.item() for k, v in terms.items()}
