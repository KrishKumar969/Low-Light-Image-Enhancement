from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_hidden(path: Path, root: Path) -> bool:
    """macOS zips add __MACOSX/ and ._* files that have image extensions but are not images."""
    return any(part.startswith(".") or part == "__MACOSX" for part in path.relative_to(root).parts)


def list_images(folder) -> list[Path]:
    root = Path(folder)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS and not is_hidden(p, root))
    if not paths:
        raise FileNotFoundError(f"No images found under {folder}")
    return paths


def load_image(path, size: int | None = None) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


def save_image(tensor: torch.Tensor, path) -> None:
    arr = (tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


class UnpairedImageFolder(Dataset):
    """Any folder of images, resized to a square (the official loader resizes to 256x256)."""

    def __init__(self, folder, size: int = 256):
        self.paths = list_images(folder)
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return load_image(self.paths[idx], self.size)
