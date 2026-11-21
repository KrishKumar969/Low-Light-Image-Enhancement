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
