import numpy as np
import torch
import torch.nn as nn
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models import detection as tvd
from torchvision.ops import box_iou

from .exdark import CLASSES, EXDARK_TO_COCO

DETECTORS = {
    "frcnn": (tvd.fasterrcnn_resnet50_fpn, tvd.FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    "frcnn_v2": (tvd.fasterrcnn_resnet50_fpn_v2, tvd.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1),
}


def coco_to_exdark_map(categories: list[str]) -> dict[int, int]:
    """Maps the detector's COCO label indices to ExDark class indices; other COCO classes are dropped."""
    index = {name: i for i, name in enumerate(categories)}
    return {index[coco]: CLASSES.index(ex) for ex, coco in EXDARK_TO_COCO.items()}


class FrozenDetector:
    """COCO-pretrained detector with frozen weights (gradients can still flow to the input image)."""

    def __init__(self, name: str = "frcnn_v2", device: str = "cpu"):
        builder, weights = DETECTORS[name]
        self.model = builder(weights=weights).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.label_map = coco_to_exdark_map(weights.meta["categories"])
        self.device = device

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> dict:
        out = {k: v.cpu() for k, v in self.model([image.to(self.device)])[0].items()}
        keep = torch.tensor([int(l) in self.label_map for l in out["labels"]], dtype=torch.bool)
        labels = torch.tensor([self.label_map[int(l)] for l in out["labels"][keep]], dtype=torch.int64)
        return {"boxes": out["boxes"][keep], "scores": out["scores"][keep], "labels": labels}


# COCO-pretrained Ultralytics models for the Phase 2(b) benchmark; weights download on first use.
YOLO_DETECTORS = [f"{family}{size}" for family in ("yolov8", "yolo11") for size in "nsmlx"]


class YOLODetector:
    """COCO-pretrained Ultralytics YOLO (YOLOv8 or YOLO11), used as it comes: its own letterbox resize to `imgsz`,
    and the confidence (0.001) and NMS IoU (0.7) thresholds of Ultralytics' own COCO validation. Same output as
    FrozenDetector: boxes in the input image's pixels, ExDark class indices, other COCO classes dropped."""

    def __init__(self, name: str = "yolov8x", device: str = "cpu", imgsz: int = 640, conf: float = 0.001,
                 iou: float = 0.7, max_det: int = 100):
        import ultralytics  # optional dependency, only needed for these detectors

        if device.startswith("cuda"):
            # Start CUDA before Ultralytics selects the device: it rewrites CUDA_VISIBLE_DEVICES, which would change
            # the GPU this process uses only if CUDA hadn't started yet (matters when parallel jobs use different GPUs).
            torch.zeros(1, device=device)
            device = device.split(":")[1] if ":" in device else "0"
        self.model = ultralytics.YOLO(f"{name}.pt")
        index = {coco: i for i, coco in self.model.names.items()}
        self.label_map = {index[coco]: CLASSES.index(ex) for ex, coco in EXDARK_TO_COCO.items()}
        self.predict_args = {"imgsz": imgsz, "conf": conf, "iou": iou, "max_det": max_det, "device": device,
                             "verbose": False}
        self.version = f"ultralytics {ultralytics.__version__}"

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> dict:
        # Ultralytics reads numpy arrays as OpenCV images: HWC, uint8, BGR.
        bgr = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).flip(-1).cpu().numpy()
        boxes = self.model.predict(np.ascontiguousarray(bgr), **self.predict_args)[0].boxes
        xyxy, scores, cls = boxes.xyxy.cpu().float(), boxes.conf.cpu().float(), boxes.cls.cpu().long()
        keep = torch.tensor([int(c) in self.label_map for c in cls], dtype=torch.bool)
        labels = torch.tensor([self.label_map[int(c)] for c in cls[keep]], dtype=torch.int64)
        return {"boxes": xyxy[keep], "scores": scores[keep], "labels": labels}


def build_detector(name: str, device: str = "cpu"):
    """Faster R-CNN (DETECTORS) or Ultralytics YOLO (YOLO_DETECTORS), all with the same call and output."""
    return YOLODetector(name, device) if name in YOLO_DETECTORS else FrozenDetector(name, device)


class DetectionLoss:
    """Training losses of a frozen COCO-pretrained detector on enhanced images (the Phase 2 fifth loss).

    Sums torchvision's four Faster R-CNN training losses (RPN objectness and box regression, ROI classification
    and box regression) for the ExDark boxes, mapped to COCO labels. The detector itself never changes: its
    parameters have requires_grad off, and its batch-norm layers stay in inference mode (the v2 model has
    BatchNorm in its FPN, RPN and box heads, which train mode would otherwise update with batch statistics).
    Gradients flow only to the input images, i.e. back into the enhancer.
    pretrained=False builds the same network with random weights, without downloading anything (for tests).
    """

    def __init__(self, name: str = "frcnn_v2", device: str = "cpu", pretrained: bool = True):
        builder, weights = DETECTORS[name]
        if pretrained:
            self.model = builder(weights=weights)
        else:
            self.model = builder(weights=None, weights_backbone=None, num_classes=len(weights.meta["categories"]))
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        exdark_to_coco = {v: k for k, v in coco_to_exdark_map(weights.meta["categories"]).items()}
        self.coco_labels = torch.tensor([exdark_to_coco[i] for i in range(len(CLASSES))])
        self.device = device

    def __call__(self, images: list[torch.Tensor], boxes: list[torch.Tensor],
                 labels: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """images: CHW tensors in [0, 1] on the device; boxes: (N, 4) xyxy in each image's pixels;
        labels: (N,) ExDark class indices. Returns (summed loss, each term as a float)."""
        targets = [{"boxes": b.to(self.device), "labels": self.coco_labels[l.cpu()].to(self.device)}
                   for b, l in zip(boxes, labels)]
        self.model.train()  # torchvision detectors only return losses in train mode
        for m in self.model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        try:
            losses = self.model(images, targets)
        finally:
            self.model.eval()
        return sum(losses.values()), {k: float(v.detach()) for k, v in losses.items()}


def match_counts(pred: dict, gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                 iou_threshold: float = 0.5, score_threshold: float = 0.5) -> dict[int, list[int]]:
    """Greedy per-class matching. Returns {class: [n_gt, true_pos, false_pos]}."""
    counts = {}
    keep = pred["scores"] >= score_threshold
    boxes, scores, labels = pred["boxes"][keep], pred["scores"][keep], pred["labels"][keep]
    for c in set(gt_labels.tolist()) | set(labels.tolist()):
        g = gt_boxes[gt_labels == c]
        order = scores[labels == c].argsort(descending=True)
        p = boxes[labels == c][order]
        used = torch.zeros(len(g), dtype=torch.bool)
        tp = 0
        if len(g) and len(p):
            ious = box_iou(p, g)
            for i in range(len(p)):
                cand = ious[i].clone()
                cand[used] = -1
                j = int(cand.argmax())
                if cand[j] >= iou_threshold:
                    used[j] = True
                    tp += 1
        counts[c] = [len(g), tp, len(p) - tp]
    return counts


class DetectionScorer:
    def __init__(self, iou_threshold: float = 0.5, score_threshold: float = 0.5):
        self.map = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
        self.map50 = MeanAveragePrecision(iou_type="bbox", class_metrics=True, iou_thresholds=[0.5])
        self.iou_threshold, self.score_threshold = iou_threshold, score_threshold
        self.counts = {c: [0, 0, 0] for c in range(len(CLASSES))}
        self.n_images = 0

    def update(self, pred: dict, gt_boxes: torch.Tensor, gt_labels: torch.Tensor):
        target = {"boxes": gt_boxes, "labels": gt_labels}
        self.map.update([pred], [target])
        self.map50.update([pred], [target])
        for c, (n, tp, fp) in match_counts(pred, gt_boxes, gt_labels, self.iou_threshold, self.score_threshold).items():
            self.counts[c][0] += n
            self.counts[c][1] += tp
            self.counts[c][2] += fp
        self.n_images += 1

    def compute(self) -> dict:
        full, at50 = self.map.compute(), self.map50.compute()
        # reshape(-1): torchmetrics returns 0-d tensors when only one class is present.
        ap = dict(zip(full["classes"].reshape(-1).tolist(), full["map_per_class"].reshape(-1).tolist()))
        ap50 = dict(zip(at50["classes"].reshape(-1).tolist(), at50["map_per_class"].reshape(-1).tolist()))
        per_class = {}
        for c, (n, tp, fp) in self.counts.items():
            if n == 0 and fp == 0:
                continue
            per_class[CLASSES[c]] = {
                "ap": ap.get(c, -1.0), "ap50": ap50.get(c, -1.0), "n_gt": n, "detected": tp,
                "false_pos": fp, "recall": tp / n if n else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0,
            }
        total_gt = sum(v[0] for v in self.counts.values())
        total_tp = sum(v[1] for v in self.counts.values())
        return {
            "n_images": self.n_images, "map": float(full["map"]), "map_50": float(full["map_50"]),
            "map_75": float(full["map_75"]), "n_gt": total_gt, "detected": total_tp,
            "recall": total_tp / total_gt if total_gt else 0.0, "per_class": per_class,
        }
