# Results so far

Summaries of the Kaggle evaluations. The raw outputs (`results.zip` from each Kaggle version) are kept outside the repo;
the `source` column of `master_table.csv` names the zip each row came from.

| File | Contents |
|---|---|
| `findings.md` | What the results show, with the main numbers, and open questions |
| `master_table.csv` | Every model: ExDark test mAP and AP50, ExDark val mAP (Phase 2(a) only), LOL PSNR / SSIM / NIQE |
| `per_class_test_AP.csv` | ExDark test AP (COCO mAP@[.5:.95], %) for each of the 12 classes, per model |
| `phase2b_yolo.csv` | Phase 2(b): YOLOv8x and YOLO11x on every input (mAP, vehicle mAP, car AP, cars found, false alarms), with the Faster R-CNN rows |

Detector: frozen COCO-pretrained Faster R-CNN v2 (torchvision), the same for every model; Phase 2(b) adds YOLOv8x and YOLO11x (ultralytics 8.4.227). ExDark split: the official
one (train 3,000 / val 1,800 / test 2,563). LOL: the 15 eval15 pairs. Evaluation is deterministic, so the reference
rows (raw images, official weights) came out identical in every Kaggle version.
