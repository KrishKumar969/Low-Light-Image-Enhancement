"""Detection accuracy on ExDark with a frozen COCO-pretrained detector, before vs after enhancement.

python detect_eval.py --images data/ExDark/images --annotations data/ExDark/annotations \
    --split-file data/ExDark/imageclasslist.txt --split test --method identity --out results/exdark/identity.json

--detector frcnn_v2 (default) or frcnn for torchvision's Faster R-CNN; yolov8n ... yolov8x or yolo11n ... yolo11x
for Ultralytics YOLO (pip install ultralytics; the weights download on first use).
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from zerodce.data import load_image
from zerodce.detection import DETECTORS, YOLO_DETECTORS, DetectionScorer, build_detector
from zerodce.exdark import CLASSES, build_samples
from zerodce.methods import METHODS, build_enhancer


def resize_longest(img: torch.Tensor, max_size: int) -> tuple[torch.Tensor, float]:
    h, w = img.shape[1:]
    if not max_size or max(h, w) <= max_size:
        return img, 1.0
    scale = max_size / max(h, w)
    size = (round(h * scale), round(w * scale))
    return F.interpolate(img[None], size=size, mode="bilinear", antialias=True, align_corners=False)[0], scale


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="ExDark image root (class subfolders are fine)")
    p.add_argument("--annotations", required=True, help="ExDark annotation root")
    p.add_argument("--split-file", help="imageclasslist.txt")
    p.add_argument("--split", choices=["all", "train", "val", "test"], help="default: test with a split file, else all")
    p.add_argument("--method", choices=METHODS, default="identity")
    p.add_argument("--weights")
    p.add_argument("--gamma", type=float, default=2.2)
    p.add_argument("--detector", choices=list(DETECTORS) + YOLO_DETECTORS, default="frcnn_v2")
    p.add_argument("--classes", nargs="+", choices=CLASSES, help="only score these classes, e.g. car bicycle motorbike bus")
    p.add_argument("--max-size", type=int, default=1333, help="downscale so the longer side is at most this")
    p.add_argument("--score-threshold", type=float, default=0.5, help="confidence threshold for detection counts")
    p.add_argument("--limit", type=int, help="only the first N images, for quick checks")
    p.add_argument("--out", help="JSON results file")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    split = args.split or ("test" if args.split_file else "all")
    samples, missing = build_samples(args.images, args.annotations, args.split_file, split)
    if missing:
        print(f"warning: {missing} images in the {split} split have no annotation file and were skipped")
    samples = samples[: args.limit] if args.limit else samples
    if not samples:
        raise SystemExit("no annotated images found; check --images/--annotations/--split-file")

    try:
        enhance = build_enhancer(args.method, args.weights, args.gamma, args.device)
    except ValueError as e:
        raise SystemExit(str(e))
    detector = build_detector(args.detector, args.device)
    keep_classes = torch.tensor([CLASSES.index(c) for c in args.classes]) if args.classes else None
    scorer = DetectionScorer(score_threshold=args.score_threshold)

    for s in tqdm(samples):
        img, scale = resize_longest(load_image(s.image), args.max_size)
        pred = detector(enhance(img))
        boxes, labels = s.boxes * scale, s.labels
        if keep_classes is not None:
            g, k = torch.isin(labels, keep_classes), torch.isin(pred["labels"], keep_classes)
            boxes, labels = boxes[g], labels[g]
            pred = {key: v[k] for key, v in pred.items()}
        scorer.update(pred, boxes, labels)

    results = {
        "method": args.method, "weights": args.weights, "detector": args.detector,
        "detector_version": getattr(detector, "version", None), "split": split,
        "classes": args.classes or "all", "score_threshold": args.score_threshold, **scorer.compute(),
    }
    print(f"\n{args.method} | {args.detector} | {results['n_images']} images | "
          f"mAP {results['map']:.4f}  AP50 {results['map_50']:.4f}  "
          f"detected {results['detected']}/{results['n_gt']} at score >= {args.score_threshold}")
    print(f"{'class':<10}{'AP':>8}{'AP50':>8}{'GT':>7}{'found':>7}{'recall':>8}")
    for c, r in results["per_class"].items():
        print(f"{c:<10}{r['ap']:>8.3f}{r['ap50']:>8.3f}{r['n_gt']:>7}{r['detected']:>7}{r['recall']:>8.2f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
