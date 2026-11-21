"""ExDark annotations (Loh & Chan, 2019): one `<image name>.txt` per image, `% bbGt` header,
then `Class left top width height ...` per object. Split list: imageclasslist.txt, last column 1/2/3."""
from dataclasses import dataclass
from pathlib import Path

import random

import torch
from torch.utils.data import Dataset

from .data import is_hidden, list_images, load_image_max_side

# ExDark class -> COCO category name used by torchvision detectors.
EXDARK_TO_COCO = {
    "bicycle": "bicycle", "boat": "boat", "bottle": "bottle", "bus": "bus", "car": "car", "cat": "cat",
    "chair": "chair", "cup": "cup", "dog": "dog", "motorbike": "motorcycle", "people": "person",
    "table": "dining table",
}
CLASSES = list(EXDARK_TO_COCO)
SPLIT_CODES = {"train": 1, "val": 2, "test": 3}


@dataclass
class Sample:
    image: Path
    boxes: torch.Tensor  # (N, 4) xyxy in original pixel coordinates
    labels: torch.Tensor  # (N,) indices into CLASSES


def parse_annotation(path) -> tuple[torch.Tensor, torch.Tensor]:
    boxes, labels = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("%"):
            # The ExDark README specifies the header as the first 16 characters ("% bbGt version=3").
            line = line[16:]
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = parts[0].lower()
        if cls not in EXDARK_TO_COCO:
            raise ValueError(f"unknown class {parts[0]!r} in {path}")
        left, top, w, h = map(float, parts[1:5])
        if w <= 0 or h <= 0:
            continue
        boxes.append([left, top, left + w, top + h])
        labels.append(CLASSES.index(cls))
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.tensor(labels, dtype=torch.int64)


def load_split(path) -> dict[str, int]:
    split = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].isdigit():
            split[parts[0].lower()] = int(parts[-1])
    if not split:
        raise ValueError(f"no split entries parsed from {path}")
    return split


def build_samples(image_root, ann_root, split_file=None, split: str = "all") -> tuple[list[Sample], int]:
    """Returns the samples and how many selected images had no annotation file."""
    ann_index = {}
    for p in Path(ann_root).rglob("*.txt"):
        if is_hidden(p, Path(ann_root)):
            continue
        name = p.name[:-4].lower()  # "2015_00001.png.txt" -> "2015_00001.png"
        ann_index[name] = p
        ann_index.setdefault(Path(name).stem, p)

    wanted = None
    if split != "all":
        if split_file is None:
            raise ValueError("a split file is needed to select the train/val/test split")
        codes = load_split(split_file)
        wanted = {name for name, code in codes.items() if code == SPLIT_CODES[split]}

    samples, missing = [], 0
    for img in list_images(image_root):
        key = img.name.lower()
        if wanted is not None and key not in wanted:
            continue
        ann = ann_index.get(key) or ann_index.get(img.stem.lower())
        if ann is None:
            missing += 1
            continue
        boxes, labels = parse_annotation(ann)
        samples.append(Sample(img, boxes, labels))
    return samples, missing


class ExDarkDetectionSet(Dataset):
    """ExDark images with their boxes, for detection-aware fine-tuning.

    Each item is (image CHW float in [0, 1], boxes xyxy in the resized image's pixels, labels as CLASSES indices).
    Images are downscaled so the longer side is at most max_size (the detector upsamples them again internally,
    exactly as at evaluation). flip=True mirrors an image and its boxes horizontally with probability 0.5.
    Boxes are clipped to the image; any left thinner than 1 pixel are dropped (torchvision rejects them).
    """

    def __init__(self, samples: list[Sample], max_size: int = 512, flip: bool = True):
        self.samples, self.max_size, self.flip = samples, max_size, flip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img, scale = load_image_max_side(s.image, self.max_size)
        h, w = img.shape[1:]
        boxes = s.boxes * scale
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        keep = (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
        boxes, labels = boxes[keep], s.labels[keep]
        if self.flip and random.random() < 0.5:
            img = img.flip(-1)
            boxes = torch.stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], dim=1)
        return img, boxes, labels


def collate_lists(batch):
    """Keeps images of different sizes as lists: (images, boxes, labels)."""
    return tuple(list(x) for x in zip(*batch))
