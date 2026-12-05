import numpy as np
import pytest
import torch
from PIL import Image

import sys
from types import ModuleType, SimpleNamespace

from zerodce.detection import (DETECTORS, YOLO_DETECTORS, DetectionScorer, YOLODetector, coco_to_exdark_map,
                               match_counts)
from zerodce.exdark import CLASSES, build_samples, load_split, parse_annotation


def write_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(path)


def test_parse_annotation_converts_to_xyxy(tmp_path):
    ann = tmp_path / "a.png.txt"
    ann.write_text("% bbGt version=3\nPeople 10 20 30 40 0 0 0 0 0 0 0\nMotorbike 0 0 5 5 0 0 0 0 0 0 0\nCar 1 1 0 4 0 0 0 0 0 0 0\n")
    boxes, labels = parse_annotation(ann)
    assert boxes.tolist() == [[10, 20, 40, 60], [0, 0, 5, 5]]
    assert [CLASSES[i] for i in labels] == ["people", "motorbike"]


def test_parse_annotation_header_on_same_line_as_first_object(tmp_path):
    ann = tmp_path / "a.png.txt"
    ann.write_text("% bbGt version=3Bicycle 204 28 271 193 0 0 0 0 0 0 0\nCar 1 2 3 4 0 0 0 0 0 0 0\n")
    boxes, labels = parse_annotation(ann)
    assert boxes.tolist() == [[204, 28, 475, 221], [1, 2, 4, 6]]
    assert [CLASSES[i] for i in labels] == ["bicycle", "car"]


def test_macos_zip_junk_is_ignored(tmp_path):
    write_image(tmp_path / "img" / "Car" / "2015_00001.png")
    (tmp_path / "img" / "__MACOSX" / "Car").mkdir(parents=True)
    (tmp_path / "img" / "__MACOSX" / "Car" / "._2015_00001.png").write_bytes(b"not an image")
    (tmp_path / "img" / "Car" / "._2015_00001.png").write_bytes(b"not an image")
    (tmp_path / "ann" / "Car").mkdir(parents=True)
    (tmp_path / "ann" / "Car" / "2015_00001.png.txt").write_text("% bbGt version=3\nCar 1 1 4 4\n")
    samples, missing = build_samples(tmp_path / "img", tmp_path / "ann")
    assert [s.image.name for s in samples] == ["2015_00001.png"] and missing == 0


def test_parse_annotation_rejects_unknown_class(tmp_path):
    ann = tmp_path / "a.png.txt"
    ann.write_text("% bbGt version=3\nTruck 1 1 4 4 0 0 0 0 0 0 0\n")
    with pytest.raises(ValueError):
        parse_annotation(ann)


def test_split_and_annotation_lookup(tmp_path):
    for name, cls in [("2015_00001.png", "Car"), ("2015_00002.JPG", "Dog"), ("2015_00003.jpg", "Cup")]:
        write_image(tmp_path / "img" / cls / name)
    (tmp_path / "ann" / "Car").mkdir(parents=True)
    (tmp_path / "ann" / "Dog").mkdir(parents=True)
    (tmp_path / "ann" / "Car" / "2015_00001.png.txt").write_text("% bbGt version=3\nCar 1 1 4 4\n")
    (tmp_path / "ann" / "Dog" / "2015_00002.txt").write_text("% bbGt version=3\nDog 1 1 4 4\n")
    split = tmp_path / "imageclasslist.txt"
    split.write_text("Name | Class | Light | In/Out | Train/Val/Test\n2015_00001.png 5 1 1 3\n"
                     "2015_00002.jpg 9 1 1 3\n2015_00003.jpg 8 1 1 1\n")
    assert load_split(split)["2015_00001.png"] == 3

    test, missing = build_samples(tmp_path / "img", tmp_path / "ann", split, "test")
    assert sorted(s.image.name for s in test) == ["2015_00001.png", "2015_00002.JPG"] and missing == 0
    train, missing = build_samples(tmp_path / "img", tmp_path / "ann", split, "train")
    assert train == [] and missing == 1


@pytest.mark.parametrize("name", list(DETECTORS))
def test_every_exdark_class_maps_to_a_coco_category(name):
    categories = DETECTORS[name][1].meta["categories"]
    mapping = coco_to_exdark_map(categories)
    assert sorted(mapping.values()) == list(range(len(CLASSES)))
    assert categories[[k for k, v in mapping.items() if CLASSES[v] == "people"][0]] == "person"


def test_match_counts():
    gt = torch.tensor([[0., 0, 10, 10], [20, 20, 30, 30]])
    gt_labels = torch.tensor([4, 4])
    pred = {"boxes": torch.tensor([[0., 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]]),
            "scores": torch.tensor([0.9, 0.8, 0.7, 0.3]), "labels": torch.tensor([4, 4, 4, 4])}
    # The duplicate and the far box are false positives; the last box is below the threshold.
    assert match_counts(pred, gt, gt_labels, score_threshold=0.5) == {4: [2, 1, 2]}
    assert match_counts(pred, gt, gt_labels, score_threshold=0.0) == {4: [2, 2, 2]}


def test_scorer_perfect_predictions():
    scorer = DetectionScorer()
    gt = torch.tensor([[0., 0, 10, 10], [20, 20, 40, 40]])
    labels = torch.tensor([4, 10])
    scorer.update({"boxes": gt, "scores": torch.tensor([0.9, 0.9]), "labels": labels}, gt, labels)
    r = scorer.compute()
    assert r["map"] == pytest.approx(1.0) and r["detected"] == 2 and r["recall"] == 1.0
    assert set(r["per_class"]) == {"car", "people"} and r["per_class"]["car"]["ap50"] == pytest.approx(1.0)


COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
          "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]


class FakeYOLO:
    """Stands in for ultralytics.YOLO: COCO-80 names, fixed predictions, records what it was given."""
    names = dict(enumerate(COCO80))

    def __init__(self, weights):
        self.weights = weights

    def predict(self, image, **kwargs):
        self.image, self.kwargs = image, kwargs
        boxes = SimpleNamespace(xyxy=torch.tensor([[1., 2, 3, 4], [5, 6, 7, 8], [0, 0, 9, 9]]),
                                conf=torch.tensor([0.9, 0.8, 0.7]), cls=torch.tensor([2., 7, 0]))  # car, truck, person
        return [SimpleNamespace(boxes=boxes)]


def test_yolo_detector_maps_coco80_to_exdark(monkeypatch):
    fake = ModuleType("ultralytics")
    fake.YOLO, fake.__version__ = FakeYOLO, "test"
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    det = YOLODetector("yolov8n", "cpu")
    assert det.model.weights == "yolov8n.pt" and sorted(det.label_map.values()) == list(range(len(CLASSES)))
    image = torch.zeros(3, 4, 5)
    image[0] = 1.0  # pure red
    out = det(image)
    seen = det.model.image
    assert seen.shape == (4, 5, 3) and seen.dtype == np.uint8 and (seen[..., 2] == 255).all() and (seen[..., 0] == 0).all()
    assert det.model.kwargs["conf"] == 0.001 and det.model.kwargs["device"] == "cpu"
    # The truck has no ExDark class and is dropped; car and person map to ExDark's car and people.
    assert [CLASSES[i] for i in out["labels"]] == ["car", "people"]
    assert out["boxes"].tolist() == [[1, 2, 3, 4], [0, 0, 9, 9]] and out["scores"].tolist() == pytest.approx([0.9, 0.7])


def test_detector_names_are_distinct():
    assert not set(DETECTORS) & set(YOLO_DETECTORS) and "yolov8x" in YOLO_DETECTORS and "yolo11x" in YOLO_DETECTORS
