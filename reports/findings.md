# Findings so far (updated 5 Dec 2026: Phase 2(a) complete, Phase 2(c) trained, not yet evaluated)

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

## 8. Phase 2(c) ablations (trained 5 Dec on Colab; evaluation pending)
- Seven runs from scratch on SICE Part 1, seed 0, 100 epochs, one change each from the official settings:
  exposure level 0.4 / 0.5 / 0.7 (default 0.6), and each of the four loss weights set to 0.
- Baseline: Phase 1 seed 0 at epoch 100 (27.96 mAP, 16.94 PSNR).
- `no_col` collapsed during training: its losses stop changing from epoch 2 and the smoothness loss is exactly 0
  from epoch 3, so the network produces the same curve everywhere. With one seed we can't tell whether this always
  happens without the colour constancy loss.
- The exposure sweep tests the brightness explanation: if brightening causes the detection drop, mAP should go up as
  the exposure level goes down. Evaluation: `notebooks/kaggle_phase2c_eval.ipynb`.
