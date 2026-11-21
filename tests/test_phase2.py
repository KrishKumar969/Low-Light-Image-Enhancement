"""Phase 2 (detection-aware fine-tuning). Detectors are built with random weights, so nothing is downloaded."""
import csv
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

import finetune_det
import zerodce.exdark as exdark
from zerodce import DCENet, load_model
from zerodce.detection import DetectionLoss
from zerodce.exdark import CLASSES, ExDarkDetectionSet, Sample


def small_inputs(det: DetectionLoss):
    # Keep the detector's internal resize small so the test is quick on a CPU.
    det.model.transform.min_size, det.model.transform.max_size = (128,), 192
    torch.manual_seed(0)
    images = [torch.rand(3, 96, 128, requires_grad=True), torch.rand(3, 80, 80, requires_grad=True)]
    boxes = [torch.tensor([[10., 10, 60, 50], [70, 20, 120, 90]]), torch.zeros(0, 4)]
    labels = [torch.tensor([CLASSES.index("car"), CLASSES.index("people")]), torch.zeros(0, dtype=torch.int64)]
    return images, boxes, labels


@pytest.mark.parametrize("name", ["frcnn", "frcnn_v2"])
def test_detection_loss_reaches_the_image_but_never_changes_the_detector(name):
    det = DetectionLoss(name, pretrained=False)
    images, boxes, labels = small_inputs(det)
    params = {k: v.clone() for k, v in det.model.state_dict().items()}  # includes batch-norm running stats

    loss, terms = det(images, boxes, labels)
    loss.backward()

    assert set(terms) == set(finetune_det.DET_TERMS) and math.isfinite(float(loss.detach()))
    assert images[0].grad is not None and images[0].grad.abs().sum() > 0  # gradient flows back to the enhancer
    assert all(p.grad is None for p in det.model.parameters())
    assert not det.model.training
    for k, v in det.model.state_dict().items():
        assert torch.equal(v, params[k]), f"{k} changed"


def test_detection_loss_maps_exdark_labels_to_coco():
    det = DetectionLoss("frcnn", pretrained=False)
    assert int(det.coco_labels[CLASSES.index("people")]) == 1  # COCO "person"
    assert int(det.coco_labels[CLASSES.index("car")]) == 3


def write_image(path, w, h, value=40):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((h, w, 3), value, dtype=np.uint8)
    arr[:, : w // 2] = 10  # left half darker, to check flips
    Image.fromarray(arr).save(path)


def test_dataset_resizes_clips_and_flips_boxes(tmp_path, monkeypatch):
    write_image(tmp_path / "a.png", 200, 100)
    boxes = torch.tensor([[20., 10, 60, 50], [150, 80, 260, 120], [250, 10, 300, 20]])  # 2nd crosses, 3rd outside
    sample = Sample(tmp_path / "a.png", boxes, torch.tensor([4, 10, 0]))

    img, b, l = ExDarkDetectionSet([sample], max_size=100, flip=False)[0]
    assert img.shape == (3, 50, 100)
    assert b.tolist() == [[10, 5, 30, 25], [75, 40, 100, 50]] and l.tolist() == [4, 10]
    assert sample.boxes.tolist() == boxes.tolist()  # the cached sample is not modified

    monkeypatch.setattr(exdark.random, "random", lambda: 0.0)  # always flip
    img_f, b_f, _ = ExDarkDetectionSet([sample], max_size=100, flip=True)[0]
    assert torch.equal(img_f, img.flip(-1))
    assert b_f.tolist() == [[70, 5, 90, 25], [0, 40, 25, 50]]


def fake_exdark(root, n=6):
    split = ["Name | Class | Light | In/Out | Train/Val/Test"]
    for i in range(n):
        name = f"2015_{i:05d}.jpg"
        write_image(root / "images" / "Car" / name, 64, 48)
        ann = root / "annotations" / "Car" / f"{name}.txt"
        ann.parent.mkdir(parents=True, exist_ok=True)
        ann.write_text("% bbGt version=3\nCar 5 5 30 30 0 0 0 0 0 0 0\nPeople 35 10 20 30 0 0 0 0 0 0 0\n")
        split.append(f"{name} 5 1 1 {1 if i < n - 1 else 3}")  # last image is test, never trained on
    (root / "imageclasslist.txt").write_text("\n".join(split) + "\n")
    init = root / "Epoch99.pth"
    torch.manual_seed(0)
    torch.save(DCENet().state_dict(), init)  # raw state_dict, like the official release
    return init


@pytest.mark.parametrize("lam", [1.0, 0.0])
def test_finetune_runs_and_writes_loadable_checkpoints(tmp_path, lam):
    init = fake_exdark(tmp_path)
    out = tmp_path / "run"
    finetune_det.main([
        "--images", str(tmp_path / "images"), "--annotations", str(tmp_path / "annotations"),
        "--split-file", str(tmp_path / "imageclasslist.txt"), "--init", str(init), "--out", str(out),
        "--lambda-det", str(lam), "--detector", "frcnn", "--random-detector", "--epochs", "2",
        "--batch-size", "2", "--num-workers", "0", "--train-size", "64", "--max-steps", "3", "--device", "cpu",
    ])
    # 5 train images, batch 2, drop_last -> 2 steps per epoch; --max-steps 3 stops in the second epoch.
    rows = list(csv.DictReader(open(out / "train_log.csv")))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert math.isfinite(float(rows[0]["det"]))  # logged for the control run too (step 0)
    timing = json.loads((out / "timing.json").read_text())
    assert timing["steps_per_epoch"] == 2 and timing["sec_per_step"] > 0

    tuned = load_model(str(out / "epoch_002.pt"))
    start = load_model(str(init))
    assert any(not torch.equal(a, b) for a, b in zip(tuned.state_dict().values(), start.state_dict().values()))
    assert torch.load(out / "last.pt", weights_only=True)["lambda_det"] == lam
