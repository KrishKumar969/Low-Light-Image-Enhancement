import cv2
import numpy as np
import torch


def gamma_correction(img: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
    return img.clamp(0, 1).pow(1.0 / gamma)


def clahe(img: torch.Tensor, clip_limit: float = 2.0, tile: int = 8) -> torch.Tensor:
    """CLAHE on the L channel of LAB, the usual way to apply it to colour images."""
    rgb = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1)
