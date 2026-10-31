"""ExDark annotations (Loh & Chan, 2019): one `<image name>.txt` per image, `% bbGt` header,
then `Class left top width height ...` per object. Split list: imageclasslist.txt, last column 1/2/3."""
from dataclasses import dataclass
from pathlib import Path

import torch

from .data import is_hidden, list_images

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
