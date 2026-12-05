# Findings (updated 6 Dec 2026: all phases complete)

mAP = ExDark test COCO mAP (%), frozen COCO-pretrained Faster R-CNN v2. PSNR/SSIM/NIQE = LOL eval15 (15 images).
Full numbers: master_table.csv and per_class_test_AP.csv.

## 1. Our reimplementation is faithful
Ours (3 seeds, epoch 100): 28.18 ± 0.64 mAP, 16.65 ± 0.53 PSNR.
Authors' own code retrained: 28.01 mAP, 16.79 PSNR.
The released weights (30.51 mAP, 14.86 PSNR) are not reproduced by the released code and data.

## 2. Standard Zero-DCE trades detection for image quality
Across the 7 standard-trained models (our 6 runs + authors' retrain), each +1 dB PSNR costs about
1.1 mAP (r = -0.99). The released weights sit on the same line (predicted 30.2, actual 30.5): a
lower-PSNR point on the curve, not a better model. Caveat: their PSNR is outside the fitted range.

## 3. Every enhancer not trained for detection lowers it
Raw images 33.49 > CLAHE 33.14 > gamma 30.74 > official 30.51 > ours 28.18.

## 4. The detection loss fixes the gap, and lambda sets how far
Test mAP by lambda: 0 -> 25.49, 0.1 -> 25.53, 1 -> 26.39, 10 -> 30.30, 30 -> 32.91, 100 -> 34.59.
Val mAP picks lambda = 100 (33.77, vs raw 33.15 and official 31.66).

## 5. Lambda = 100 beats raw images (main result, 3 seeds)
- Test mAP 34.41 ± 0.18 (seeds: 34.59, 34.24, 34.39) vs raw 33.49 (+0.92) and official 30.51 (+3.90).
  All three seeds beat raw images on both val (33.81 ± 0.14 vs 33.15) and test.
- AP50 65.76 ± 0.14 vs raw 64.86; mAP75 31.86 ± 0.30 vs raw 30.89. Finds 5,253 objects on average vs 5,168.
- 9 of 12 classes improve in all three seeds (biggest: dog +1.7, table +1.6, boat +1.6, bicycle +1.5, bus +1.5).
  Car and motorbike improve in 2 of 3 seeds; chair is unchanged (-0.06).
- The std covers training randomness only (same test set, deterministic evaluation).

## 6. The cost: it stops being a visual enhancer
- LOL at lambda = 100: PSNR 9.46 ± 0.37, SSIM 0.366 ± 0.026 (official 14.86 / 0.563; raw 7.77 / 0.191).
- The exposure term rises from 0.70 (lambda = 0) to 1.82 (lambda = 100): the detection loss pulls outputs
  away from the brightness target, i.e. the enhancer learns a detector-friendly mapping, not a
  human-friendly one. NIQE improves (6.99 ± 0.12, close to raw 6.75), consistent with less noise amplification.
- At matched image quality it still wins: vs CLAHE (PSNR 9.13, SSIM 0.357) lambda = 100 has +1.27 mAP
  (3-seed mean) and better NIQE; vs gamma (PSNR 13.28) lambda = 30 (PSNR 12.76) has +2.2 mAP.
- Framing: lambda is a dial between image quality and detection accuracy. Report the full curve.

## 7. Open questions / limitations
- Lambda = 0.1 to 30 are single seeds; only lambda = 100 has 3 seeds.
- Lambda = 100 is again the edge of the grid and val mAP is still rising; larger lambda would move
  even further from enhancement, so the grid stops here.
- The detection loss barely falls during fine-tuning (0.421 -> 0.419 at lambda = 100): most of the
  adaptation happens in the first epoch.
- Fine-tuning without the detection loss (lambda = 0) costs 5 mAP vs its starting point (official).
- Epoch 200 gives no gain over epoch 100 for standard training.

## 8. Phase 2(c) hyperparameter ablations (trained on Colab, evaluated on Kaggle 5 Dec)
Seven runs from scratch on SICE Part 1, seed 0, 100 epochs, one change each from the official settings.
Baseline: Phase 1 seed 0 at epoch 100, re-evaluated in the same notebook (27.96 mAP, 16.94 PSNR, as in Phase 1).

| Run | mAP | vehicle mAP | car AP | cars found (of 919) | PSNR | SSIM | NIQE | output brightness |
|---|---|---|---|---|---|---|---|---|
| baseline (E = 0.6, all losses) | 27.96 | 37.24 | 32.86 | 679 | 16.94 | 0.560 | 7.90 | 0.365 |
| exposure level 0.4 | **33.94** | 43.42 | 39.48 | 765 | 9.67 | 0.391 | 7.14 | 0.130 |
| exposure level 0.5 | 31.20 | 40.55 | 36.24 | 722 | 13.81 | 0.551 | 7.68 | 0.249 |
| exposure level 0.7 | 24.75 | 33.56 | 30.11 | 635 | 15.87 | 0.513 | 7.98 | 0.524 |
| no spatial consistency loss | 27.53 | 36.98 | 32.59 | 674 | 16.97 | 0.554 | 7.93 | 0.377 |
| no exposure loss | 33.26 | 42.61 | 40.05 | 772 | 7.73 | 0.189 | 6.68 | 0.058 |
| no colour constancy loss | 1.25 | 1.89 | 2.07 | 43 | 5.98 | 0.288 | 14.39 | 0.605 |
| no illumination smoothness loss | 15.72 | 21.93 | 19.62 | 366 | 12.02 | 0.410 | 9.10 | 0.557 |
| *raw images (reference)* | 33.49 | 43.06 | 40.66 | 771 | 7.77 | 0.191 | 6.75 | |
| *lambda = 100, 3 seeds (reference)* | 34.41 ± 0.18 | 44.02 | 40.74 | 773 | 9.46 | 0.366 | 6.99 | |

Vehicle mAP = mean AP of bicycle, bus, car, motorbike. Output brightness = mean pixel value of the enhanced LOL images.

### 8.1 The exposure level controls detection almost perfectly
- mAP falls 3.1 points for every +0.1 of exposure level (0.4 -> 33.94, 0.5 -> 31.20, 0.6 -> 27.96, 0.7 -> 24.75;
  r = -0.999 over the 4 points). PSNR moves the other way (9.67 -> 16.94, then 15.87 at 0.7: past the LOL target).
- This confirms the explanation from sections 2-3 directly: the brighter Zero-DCE makes the image, the worse the
  detector does. The exposure level is the main hyperparameter, and its default (0.6) is chosen for looks, not detection.

### 8.2 Why brightening hurts: noise and artefacts (rationale)
- NIQE (no-reference quality; lower = more natural) tracks mAP closely: r = -0.95 over the 7 runs that trained
  (r = -0.96 with the collapsed run). Output brightness: r = -0.98 over the 6 runs with all four losses or no spa/exp.
- Brightening a dark image multiplies its sensor noise and compression artefacts along with the signal. The detector
  was trained on normally exposed COCO photos, so amplified noise and colour shifts look unlike anything it has seen,
  while the raw dark image is just a darker version of a natural photo. The no-smoothness run shows the second route:
  without the tv loss the curve maps become noisy, producing artefacts (NIQE 9.10) and a 12-point mAP drop.

### 8.3 Is the detection loss just "brighten less"? Mostly, but not only
- Exposure level 0.4 alone reaches 33.94 mAP, slightly above raw (+0.45, one seed; Phase 1's seed std is 0.64, so
  within noise) and better on 8 of 12 classes. But it is worse than raw on car (-1.2 AP) and motorbike (-0.6), and finds
  fewer cars (765 vs 771).
- Lambda = 100 (3-seed mean) beats exposure 0.4 by 0.47 mAP at similar image quality (PSNR 9.46 vs 9.67, SSIM 0.37 vs
  0.39), and on 10 of 12 classes; the largest gains are on vehicles (motorbike +1.3, car +1.3, vehicle mAP +0.6).
- Reading: most of the detection-aware gain comes from not over-brightening (which a lower exposure target also gets),
  and the detection loss adds a smaller, class-specific gain that matters for night traffic: cars and motorbikes, where
  exposure 0.4 falls behind raw images. Caveat: one seed for exposure 0.4, and the two models start differently
  (exposure 0.4 is trained from scratch, lambda = 100 is fine-tuned from the official weights).

### 8.4 Which losses matter for detection
- Colour constancy is essential: without it training collapses at epoch 2 (losses stop changing, the smoothness loss is
  exactly 0 from epoch 3), the output is a uniform colour cast and mAP drops to 1.25.
- Illumination smoothness (tv) is next: removing it costs 12.2 mAP (noisy curve maps, see 8.2).
- The exposure loss defines the enhancement: without it the network learns almost the identity (output brightness 0.06,
  LOL PSNR 7.73 / SSIM 0.189, vs raw 7.77 / 0.191), so detection returns to the raw level (33.26 vs 33.49).
- Spatial consistency barely matters: -0.44 mAP and the same PSNR (16.97 vs 16.94); within seed noise.

### 8.5 Notes
- All ablations are single seeds; differences under about 0.6 mAP (no_spa, exposure 0.4 vs raw) are within seed noise.
- The "distance from the PSNR-mAP line" column of `summary.csv` extrapolates the section 2 line (fitted on PSNR
  14.9-17.4 dB) far outside its range for most runs; don't use it below about 15 dB.
- The `final_total_loss` of the baseline row in the hyperparameter run's `summary.csv` (0.777) is from epoch 200 of its
  log; at epoch 100, the checkpoint actually evaluated, it is 0.784. Use 0.784 when comparing with the ablations.

## 9. Phase 2(c) architecture ablations (trained and evaluated on Kaggle, 5-6 Dec)
Six DCE-Net variants trained from scratch on SICE Part 1 (seed 0, 100 epochs, official losses and settings), each with
one change from the default (7 layers, 32 channels, 8 curve iterations; 79,416 parameters). Same baseline as section 8,
re-evaluated in this notebook with identical results (27.96 mAP, 16.94 PSNR).

| Run | Parameters | mAP | vehicle mAP | car AP | cars found (of 919) | PSNR | SSIM | NIQE | output brightness | exposure loss (ep. 100) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline (7 layers, 32 ch, 8 iter.) | 79,416 | 27.96 | 37.24 | 32.86 | 679 | 16.94 | 0.560 | 7.90 | 0.365 | 0.546 |
| 4 curve iterations | 72,492 | **31.94** | 40.98 | 37.11 | 742 | 14.00 | 0.547 | 7.73 | 0.252 | 0.807 |
| 16 curve iterations | 93,264 | 23.17 | 32.84 | 28.74 | 597 | 15.02 | 0.499 | 7.88 | 0.496 | 0.311 |
| 16 channels | 23,592 | 27.58 | 36.76 | 32.31 | 675 | 17.23 | 0.558 | 7.91 | 0.379 | 0.588 |
| 64 channels | 287,832 | 27.28 | 36.71 | 32.27 | 670 | 17.13 | 0.553 | 7.90 | 0.385 | 0.543 |
| 5 layers | 51,704 | 29.52 | 38.51 | 34.31 | 704 | 16.31 | 0.570 | 8.00 | 0.322 | 0.693 |
| 9 layers | 107,128 | 25.51 | 35.04 | 30.88 | 645 | 16.80 | 0.524 | 7.87 | 0.452 | 0.446 |

Exposure loss = the weighted exposure term (w_exp = 10) at epoch 100 of training: how far outputs stay from the
exposure target E = 0.6 on the training images (higher = darker than the target).

### 9.1 Width doesn't matter: a 3.4x smaller DCE-Net works as well
- 16 channels (23,592 parameters) and 64 channels (287,832) both land within one seed std (0.64) of the default on
  detection (-0.39, -0.68 mAP) and slightly above it on PSNR (17.23, 17.13 vs 16.94), with the same SSIM and NIQE.
- So DCE-Net's capacity is not the bottleneck: a 3.4x smaller model gives the same enhancement, and a 3.6x larger one
  gains nothing. For deployment (e.g. on a vehicle camera) the 16-channel model is the better choice.

### 9.2 Iterations and depth change detection only through brightness
- Fewer curve iterations or layers -> darker outputs -> better detection; more -> brighter -> worse:
  4 iterations 31.94 (brightness 0.25), 5 layers 29.52 (0.32), default 27.96 (0.37), 9 layers 25.51 (0.45),
  16 iterations 23.17 (0.50).
- Across the 7 architecture runs, output brightness predicts mAP with r = -0.996.
- The line fitted on the exposure sweep alone (section 8.1: mAP = 36.96 - 23.65 x brightness, r = -0.998) predicts every
  architecture run within 1 mAP except 16 iterations (2.1 below it). Over all 12 runs that trained normally (hyperparameter
  and architecture ablations, excluding no_col and no_tv), r = -0.96. So the architecture changes do not change what the
  detector sees in any new way: they move the model along the same brightness-detection line as the exposure level.
- Mechanism: each curve iteration can raise a pixel at most to 2x - x^2 (LE(x) = x + a x (1 - x) with |a| <= 1), so n
  iterations reach at most 1 - (1 - x)^(2^n). With 4 iterations a pixel at 0.02 can reach at most 0.28; with 8 it can
  reach 0.99. A shallower network likely has the same effect through less capacity. So 4 iterations and 5 layers cannot
  brighten the darkest regions all the way to E = 0.6: their exposure loss stays higher (0.81, 0.69 vs 0.55). 16 iterations and 9 layers fit
  the target better (0.31, 0.45) and produce brighter, noisier images. The training loss and the detection accuracy
  correlate at r = +0.99: the better a model optimises the Zero-DCE objective, the worse it is for detection.
- 16 iterations also loses structure (SSIM 0.499, the lowest of the architecture runs), consistent with
  over-enhancement artefacts, which may explain its extra 2 mAP below the brightness line.

### 9.3 What performed better, and why (summary for the course feedback)
- No architecture beats raw images (best: 4 iterations, 31.94 vs 33.49) or detection-aware fine-tuning (34.41). The
  hyperparameter that matters most is the exposure level (section 8.1); the architecture matters only insofar as it
  limits how far the model can brighten. The best single changes for detection all reduce brightening: exposure level
  0.4 (33.94), no exposure loss (33.26, i.e. no enhancement), 4 iterations (31.94), 5 layers (29.52).
- For image quality (LOL PSNR), the best are 16 channels (17.23), 64 channels (17.13) and the default (16.94); every
  change that helps detection lowers PSNR. No standard-trained variant improves both. Only the detection loss
  (Phase 2(a)) moves above the trade-off, and only on detection.
- Rationale: the bottleneck is the training objective, not the network. Zero-DCE's losses reward reaching a fixed
  brightness, and brightening amplifies noise that a detector trained on well-lit COCO images has not seen (section 8.2).
  Changing the architecture cannot fix an objective that asks for the wrong thing; changing the objective (lower exposure
  target, or the detection loss) can.
- Caveats: single seed per variant (seed std 0.64 mAP in Phase 1); width differences are within that noise. Training
  times on Kaggle (two runs sharing a machine): 28 s/epoch (16 channels) to 89 s/epoch (64 channels); not comparable with
  the Colab timings.

## 10. Phase 2(b) night-time traffic benchmark against vanilla YOLO (Kaggle, 6 Dec)
YOLOv8x (vanilla YOLO) and YOLO11x (the newest Ultralytics model), COCO-pretrained and unchanged (ultralytics 8.4.227;
640 px letterbox, confidence 0.001, NMS IoU 0.7, at most 100 detections, as in Ultralytics' COCO validation), on the
same ExDark test split (2,563 images, 919 cars) and the same enhanced images as before. COCO classes are mapped by
name to ExDark's 12. Faster R-CNN rows are from Phases 1 and 2(a). Full table: `phase2b_yolo.csv`.

| Input | YOLOv8x mAP | YOLOv8x cars found | YOLO11x mAP | YOLO11x cars found | Faster R-CNN mAP | Faster R-CNN cars found |
|---|---|---|---|---|---|---|
| raw images (= vanilla detector) | 39.26 | 664 | 38.78 | 651 | 33.49 | 771 |
| gamma | 35.34 | 609 | 35.87 | 604 | 30.74 | 709 |
| CLAHE | 39.32 | 668 | 39.23 | 657 | 33.14 | 761 |
| official Zero-DCE | 35.85 | 600 | 36.37 | 600 | 30.51 | 708 |
| our Zero-DCE (seed 0, epoch 100) | 34.02 | 566 | 34.48 | 570 | 27.96 | 679 |
| detection-aware, lambda = 30 | 38.18 | 642 | 38.18 | 623 | 32.91 | 758 |
| detection-aware, lambda = 100 (3 seeds) | **39.38 ± 0.19** | 670 ± 4 | **39.29 ± 0.09** | 658 ± 5 | **34.41 ± 0.18** | 773 ± 5 |

Cars found = ground-truth cars detected at confidence >= 0.5 and IoU >= 0.5, out of 919.

| Car detail | YOLOv8x raw | YOLOv8x ours | YOLOv8x lambda=100 | YOLO11x raw | YOLO11x ours | YOLO11x lambda=100 |
|---|---|---|---|---|---|---|
| car AP | 46.02 | 39.50 | 45.87 ± 0.16 | 45.51 | 40.85 | 45.70 ± 0.24 |
| car recall at 0.5 | 0.723 | 0.616 | 0.729 | 0.708 | 0.620 | 0.716 |
| car false alarms | 159 | 166 | 179 | 161 | 152 | 164 |
| vehicle mAP | 49.59 | 43.87 | 49.62 ± 0.20 | 49.15 | 44.44 | 49.66 ± 0.23 |

### 10.1 The detection gap is not specific to Faster R-CNN
- Standard Zero-DCE lowers detection for every detector: our model -5.24 mAP (YOLOv8x), -4.30 (YOLO11x), -5.53 (Faster
  R-CNN, same checkpoint); the official weights -3.41, -2.41, -2.98; gamma -3.92, -2.91, -2.75. CLAHE is the only classic
  method that doesn't hurt (+0.06, +0.45, -0.35).
- With our Zero-DCE, YOLOv8x loses AP on all 12 classes (dog -9.9, motorbike -9.7, cat -8.3, car -6.5); YOLO11x on 11
  of 12. So the gap is a property of the enhanced images, not of one detector.

### 10.2 Cars at night (the course question)
- Vanilla YOLOv8x finds 664 of the 919 cars (72%) on the raw night images. After standard Zero-DCE it finds 566: 98 cars
  lost, recall down to 62%. After the official Zero-DCE, 600 (-64).
- After the detection-aware enhancer (lambda = 100) it finds 670 ± 4 (3 seeds), recall 73%: no cars lost.
- YOLO11x: 651 raw, 570 after our Zero-DCE (-81), 658 ± 5 after lambda = 100.
- Car AP after lambda = 100 equals the raw images within 0.2 for both YOLOs.

### 10.3 The detection-aware enhancer transfers to detectors it never saw
- Lambda = 100 was trained against Faster R-CNN only. On YOLO it removes the whole gap: +5.4 mAP over our standard
  Zero-DCE with YOLOv8x and +4.8 with YOLO11x, ending at the raw-image level:
  YOLOv8x 39.38 ± 0.19 vs 39.26 (+0.12; 2 of 3 seeds above raw, so within noise),
  YOLO11x 39.29 ± 0.09 vs 38.78 (+0.51; all 3 seeds above raw, 11 of 12 classes up on average).
- Its gain over raw images is smaller than with Faster R-CNN (+0.92) and the same as CLAHE's (lambda = 100 minus CLAHE:
  +0.07 for both YOLOs, vs +1.27 for Faster R-CNN). So what transfers is the removal of the harm (not over-brightening,
  section 8.3); the extra gain above raw images is mostly specific to the detector used in training.

### 10.4 Vanilla YOLO vs Faster R-CNN, and the newest YOLO
- Both YOLOs are much stronger than our Faster R-CNN on raw night images (39.26 and 38.78 vs 33.49 mAP). The best
  enhancer with Faster R-CNN (34.41) stays well below vanilla YOLO without enhancement: for night-time detection in
  practice, the choice of detector matters more than enhancement.
- The newest model is not better at night: YOLO11x is 0.48 mAP below YOLOv8x on the raw images and finds fewer cars
  (651 vs 664), although Ultralytics reports it higher on COCO (check their published numbers before citing). With
  lambda = 100 the two are equal (39.38 vs 39.29).
- Car counts at confidence 0.5 are not comparable across detectors: Faster R-CNN finds more cars (771) but with 846 false
  alarms (precision 0.48); YOLOv8x finds 664 with 159 (precision 0.81). Compare counts within a detector; across
  detectors, use AP.

### 10.5 Notes
- Evaluation is deterministic; the ± is over the three lambda = 100 enhancer seeds only.
- ExDark is a general low-light dataset; its vehicle classes (car, bus, bicycle, motorbike) stand in for night traffic.
  No traffic-camera dataset was used, which is a limitation to state in the report.
