# Fixing the Detection Gap in Zero-DCE

CS/CE 351/363 Artificial Intelligence project. Phase 1 reproduces Zero-DCE (Guo et al., CVPR 2020) from scratch and checks it against the authors' released model. Phase 2 adds a detection-aware loss, a night-time traffic benchmark against vanilla YOLO (YOLOv8) and the newest YOLO (YOLO11), and a hyperparameter/architecture study, following the course feedback.

## Status

| Phase 1 step | State |
|---|---|
| DCE-Net, iterative curve, four zero-reference losses | Done, `zerodce/` |
| Training script (official settings, all ablation knobs as flags) | Done, `train.py` |
| Inference with our checkpoints or the official `Epoch99.pth` | Done, `enhance.py` |
| PSNR / SSIM / NIQE evaluation + gamma and CLAHE baselines | Done, `evaluate.py` |
| Our network gives identical outputs to the official code with the official weights; losses match the official training script | Verified, `tests/test_official_parity.py` |
| ExDark detection evaluation with a frozen COCO-pretrained Faster R-CNN (mAP, AP50, per-class detection counts) | Done, `detect_eval.py` |
| Train on SICE Part 1 (3 seeds) and compare with the official model | Done: trained on Colab (`notebooks/phase1_colab.ipynb`), evaluated on Kaggle (`notebooks/kaggle_phase1_eval.ipynb`) |
| Reproduce the LIME-Eval detection drop on ExDark | Done on Kaggle: official Zero-DCE 30.51 vs raw images 33.49 mAP |
| Retrain with the authors' own training code | Done on Kaggle: 28.01 mAP, matching ours (28.18 ± 0.64), not the released weights |

| Phase 2 step | State |
|---|---|
| (a) Detection-aware fine-tuning: four Zero-DCE losses + λ × frozen Faster R-CNN loss, λ sweep | Done on Kaggle (`notebooks/kaggle_phase2_detloss.ipynb`, 3 versions): λ = 100 gives 34.41 ± 0.18 test mAP over 3 seeds, above raw images (33.49) and the official weights (30.51) |
| (b) Night-traffic benchmark against vanilla YOLO: YOLOv8x and YOLO11x on raw vs enhanced ExDark test images, including how many of the 919 cars are found | Done on Kaggle (`notebooks/kaggle_phase2b_yolo.ipynb`): standard Zero-DCE costs vanilla YOLOv8x 5.2 mAP and 98 of the 664 cars it finds; λ = 100, trained against Faster R-CNN only, brings both YOLOs back to the raw-image level |
| (c) Hyperparameter / architecture ablations | Done. Hyperparameters (exposure level, loss weights: 7 runs) trained on Colab (`notebooks/colab_phase2c_ablations.ipynb`) and evaluated on Kaggle (`notebooks/kaggle_phase2c_eval.ipynb`); architecture (curve iterations, channels, depth: 6 runs) trained and evaluated on Kaggle (`notebooks/kaggle_phase2c_arch.ipynb`). Detection accuracy follows output brightness; no architecture closes the gap |

## Results

ExDark test mAP (%) with the frozen COCO-pretrained Faster R-CNN; image quality on LOL eval15 (15 pairs). Full tables
and notes are in `reports/` (`findings.md` explains every result).

| Model | ExDark test mAP | LOL PSNR | LOL SSIM |
|---|---|---|---|
| Raw images (no enhancement) | 33.49 | 7.77 | 0.191 |
| CLAHE | 33.14 | 9.13 | 0.357 |
| Gamma | 30.74 | 13.28 | 0.592 |
| Official released weights | 30.51 | 14.86 | 0.563 |
| Authors' code, retrained | 28.01 | 16.79 | 0.559 |
| Ours, 3 seeds, epoch 100 | 28.18 ± 0.64 | 16.65 ± 0.53 | 0.560 |
| Detection-aware fine-tuning, λ = 10 | 30.30 | 16.03 | 0.566 |
| Detection-aware fine-tuning, λ = 30 | 32.91 | 12.76 | 0.527 |
| Detection-aware fine-tuning, λ = 100, 3 seeds | **34.41 ± 0.18** | 9.46 ± 0.37 | 0.366 ± 0.026 |

- Phase 1: our reimplementation matches the authors' own code retrained on the released data; neither reproduces
  the released weights.
- Every enhancer trained without a detection objective lowers detection accuracy. For standard training, each extra
  dB of PSNR costs about 1.1 mAP (r = −0.99 over 7 models).
- The detection loss closes the gap: at λ = 100 all three seeds beat raw images on both val and test. The price is
  image quality, so λ sets the trade-off between the two.

**Phase 2(b): vanilla YOLO on night-time images** (ExDark test, 919 cars; cars found = detected at confidence ≥ 0.5)

| Input | YOLOv8x mAP | YOLOv8x cars found | YOLO11x mAP | YOLO11x cars found |
|---|---|---|---|---|
| Raw images (vanilla YOLO) | 39.26 | 664 | 38.78 | 651 |
| CLAHE | 39.32 | 668 | 39.23 | 657 |
| Official Zero-DCE | 35.85 | 600 | 36.37 | 600 |
| Our Zero-DCE | 34.02 | 566 | 34.48 | 570 |
| Detection-aware, λ = 100, 3 seeds | 39.38 ± 0.19 | 670 ± 4 | 39.29 ± 0.09 | 658 ± 5 |

- The detection gap is not specific to Faster R-CNN: standard Zero-DCE lowers mAP for both YOLOs and loses up to 98 cars.
- The detection-aware enhancer was trained against Faster R-CNN only, yet removes the gap for YOLO too, ending at the
  raw-image level. Its extra gain above raw images (+0.92 with Faster R-CNN) mostly does not transfer.
- Vanilla YOLO on raw images beats every enhancer + Faster R-CNN combination; the newest YOLO11x is not better at night
  than YOLOv8x.

**Phase 2(c): hyperparameters and architecture** (one change each from the official settings, seed 0, 100 epochs)

- The exposure level is the main hyperparameter: each +0.1 costs 3.1 mAP (r = −0.999); exposure 0.4 gives 33.94.
- Colour constancy and illumination smoothness are essential (without them: 1.25 and 15.72 mAP); without the
  exposure loss the network learns the identity; spatial consistency barely matters.
- Width doesn't matter (16 channels, 3.4× fewer parameters, performs the same). Fewer curve iterations or layers help
  detection (4 iterations: 31.94) only because they brighten less: across all runs that trained normally, output
  brightness predicts mAP (r = −0.96). The objective, not the network, causes the gap.

## Layout

```
zerodce/model.py      DCE-Net (configurable channels / depth / curve iterations)
zerodce/losses.py     spatial consistency, exposure, colour constancy, illumination smoothness
zerodce/data.py       image-folder dataset and image I/O
zerodce/baselines.py  gamma correction, CLAHE
zerodce/methods.py    one interface for all enhancement methods
zerodce/exdark.py     ExDark annotation and split parsing, ExDark images + boxes for fine-tuning
zerodce/detection.py  frozen detectors (Faster R-CNN, YOLOv8/YOLO11), the Phase 2 detection loss, mAP and counts
train.py              training
finetune_det.py       Phase 2: detection-aware fine-tuning on ExDark
enhance.py            enhance a folder of images
evaluate.py           image-quality metrics for Zero-DCE checkpoints and the baselines
detect_eval.py        detection accuracy on ExDark before vs after enhancement
tests/                unit tests, plus parity checks against the official code (run after cloning it)
notebooks/            the Colab and Kaggle notebooks every result was produced with (see below)
reports/              results tables and findings
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest
```

There is no NVIDIA GPU on the local machine, so training runs on Colab or Kaggle (open `notebooks/phase1_colab.ipynb`). The code also runs on CPU, which is fine for tests and for enhancing a few images.

### Kaggle (Phase 1 evaluation)

Colab's Drive mount lost files written shortly before sessions ended (results, and the ~7,400 small files of the extracted ExDark), so evaluation moved to Kaggle. `notebooks/kaggle_phase1_eval.ipynb` reads everything from one private Kaggle Dataset containing the ExDark images and annotations zips, the LOL folder (or zip) and the trained `runs/` folder; it downloads `imageclasslist.txt` from the ExDark GitHub repo if the dataset doesn't include it. The notebook finds them wherever Kaggle puts them and unpacks any zips Kaggle left packed. Run it with **Save Version → Save & Run All**: it runs in the background and keeps `results.zip` and the printed tables in the version's Output.

`notebooks/kaggle_phase1_official_retrain.ipynb` retrains Zero-DCE with the authors' own `lowlight_train.py` (only two library-compatibility fixes) on the same SICE images, then evaluates it like ours. It separates "our implementation differs" from "the released weights can't be reproduced from the released data". It also needs the `sice_part1/train_data` folder in the Kaggle dataset.

### Kaggle (Phase 2: detection-aware fine-tuning)

`notebooks/kaggle_phase2_detloss.ipynb` needs the Phase 2 code on GitHub (it clones the repo), and the same Kaggle dataset with ExDark and LOL. It times a few training steps first, then fine-tunes the official weights for each λ in `LAMBDAS` and each seed in `SEEDS` (two jobs at a time, one per T4), and scores each on ExDark val (to choose λ), ExDark test and LOL. Runs that wouldn't finish within `MAX_HOURS` are skipped and listed, to run in another version. Everything ends up in `results.zip`, rebuilt after every stage. The notebook's first cell lists the three versions run so far and their settings (λ sweep, then λ = 30 and 100, then two more seeds of λ = 100); the results cell reads every run in `results/phase2`, so unzipping several versions' `results.zip` into one folder gives the combined table.

### Kaggle (Phase 2(b): benchmark against vanilla YOLO)

`notebooks/kaggle_phase2b_yolo.ipynb` runs YOLOv8x (vanilla YOLO) and YOLO11x, COCO-pretrained and unchanged, on the ExDark test split: on the raw images, and after gamma, CLAHE, the official Zero-DCE, our Zero-DCE and our detection-aware Zero-DCE (λ = 30 and 100). It reports mAP, vehicle mAP, car AP and how many of the 919 cars are found, next to the Faster R-CNN numbers from Phases 1 and 2(a). It needs the usual dataset plus one made from the Phase 2(a) `results.zip` files (for the λ checkpoints). The detection-aware enhancer was trained against Faster R-CNN only, so this also shows whether its gain carries over to other detectors.

### Colab (Phase 2(c): ablation training)

`notebooks/colab_phase2c_ablations.ipynb` trains Zero-DCE from scratch on SICE Part 1 with one change from the official setting per run. Hyperparameters: exposure level 0.4, 0.5 or 0.7 (default 0.6), or one of the four loss weights set to 0 (`runs/phase2c/`). Architecture: 4 or 16 curve iterations (default 8), 16 or 64 channels (default 32), 5 or 9 layers (default 7) (`runs/phase2c_arch/`). All use seed 0 and 100 epochs, about 50 minutes each on a T4. Checkpoints go to Drive, and re-running a training cell skips finished runs and resumes the others. The hyperparameter runs were trained this way; the architecture runs were trained on Kaggle instead (below), when Colab's GPU time ran out.

### Kaggle (Phase 2(c): architecture runs)

`notebooks/kaggle_phase2c_arch.ipynb` trains the six architecture variants on Kaggle's two T4s (two at a time, slowest first, about 3 hours), then evaluates them with the baseline like `kaggle_phase2c_eval.ipynb` (about 1 more hour). It needs only the usual dataset, which includes the SICE Part 1 training images. `results.zip` also holds the trained models.

### Kaggle (Phase 2(c) evaluation)

`notebooks/kaggle_phase2c_eval.ipynb` scores whichever ablation models are attached on ExDark test and LOL, against Phase 1's seed 0 at epoch 100 (same seed and epochs, default settings). It needs the usual dataset plus a second one with the `phase2c` or `phase2c_arch` folder from Drive. It also reports how bright each model's outputs are, and how far each one lands from the PSNR-vs-mAP line of the standard-trained models.

## Data and official code

The Colab notebook downloads all of these itself. For a local copy, use the same sources:

| What | Source (from the authors' own pages) | Put it in |
|---|---|---|
| Official code + pretrained `Epoch99.pth` + test images | https://github.com/Li-Chongyi/Zero-DCE | `third_party/Zero-DCE` |
| SICE Part 1 training images | Google Drive file `1GAB3uGsmAyLgtDBDONbil08vVu5wJcG3` (Zero-DCE README) | `data/sice_part1/` |
| LOL (485 train / 15 test pairs) | Google Drive file `157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB` (https://daooshee.github.io/BMVC2018website/) | `data/LOL/` (the test pairs are in its `eval15/{low,high}`) |
| ExDark images (7,363, 12 classes, 1.5 GB) | Google Drive file `1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx` (ExDark `Dataset/README.md`) | `data/ExDark/images/` |
| ExDark annotations | Google Drive file `1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i` (ExDark `Groundtruth/README.md`) | `data/ExDark/annotations/` |
| ExDark split (train 3,000 / val 1,800 / test 2,563) | `Groundtruth/imageclasslist.txt` in https://github.com/cs-chan/Exclusively-Dark-Image-Dataset | `data/ExDark/imageclasslist.txt` |

`pip install gdown`, then `gdown <file id>` downloads a Google Drive file. Folder layout inside the zips doesn't matter: images and annotations are found recursively.

`git clone https://github.com/Li-Chongyi/Zero-DCE third_party/Zero-DCE` enables the parity tests in `tests/test_official_parity.py`.

## Commands

Train with the paper's settings (one seed):

```bash
python train.py --data data/sice_part1 --out runs/baseline_seed0 --seed 0
```

Compare our reproduction with the official model and the baselines on LOL:

```bash
python evaluate.py --low data/LOL/eval15/low --high data/LOL/eval15/high --method zerodce --weights runs/baseline_seed0/epoch_200.pt --out results/lol/ours_seed0.csv
python evaluate.py --low data/LOL/eval15/low --high data/LOL/eval15/high --method zerodce --weights third_party/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth --out results/lol/official.csv
python evaluate.py --low data/LOL/eval15/low --high data/LOL/eval15/high --method identity --out results/lol/identity.csv
python evaluate.py --low data/LOL/eval15/low --high data/LOL/eval15/high --method gamma --out results/lol/gamma.csv
python evaluate.py --low data/LOL/eval15/low --high data/LOL/eval15/high --method clahe --out results/lol/clahe.csv
```

Detection gap on ExDark (test split), unenhanced vs enhanced, with a frozen COCO-pretrained Faster R-CNN:

```bash
python detect_eval.py --images data/ExDark/images --annotations data/ExDark/annotations --split-file data/ExDark/imageclasslist.txt --method identity --out results/exdark/identity.json
python detect_eval.py --images data/ExDark/images --annotations data/ExDark/annotations --split-file data/ExDark/imageclasslist.txt --method zerodce --weights third_party/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth --out results/exdark/official.json
```

It reports COCO mAP, AP50 and, per class, how many ground-truth objects were found at confidence >= 0.5. Use `--classes car bicycle motorbike bus` to score vehicles only, `--detector frcnn` for the original Faster R-CNN, `--detector yolov8x` or `--detector yolo11x` (any size, n to x) for Ultralytics YOLO, and `--limit 50` for a quick check. YOLO is used as it comes: its own 640 px letterbox and the confidence (0.001) and NMS (0.7) thresholds of Ultralytics' COCO validation. LIME-Eval reported 35.0 → 34.0 mAP with its own detector setup, so our absolute numbers will differ; what we are reproducing is the direction of the change (Zero-DCE lowering detection accuracy).

Phase 2(a), detection-aware fine-tuning from the official weights (λ = 0 is the control: same images and schedule, no detection loss). It trains on ExDark's train split only; choose λ on val and report test:

```bash
python finetune_det.py --images data/ExDark/images --annotations data/ExDark/annotations --split-file data/ExDark/imageclasslist.txt --init third_party/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth --lambda-det 1 --amp --out runs/phase2/lam1
python detect_eval.py --images data/ExDark/images --annotations data/ExDark/annotations --split-file data/ExDark/imageclasslist.txt --split val --method zerodce --weights runs/phase2/lam1/epoch_005.pt --out results/phase2/val/lam1.json
```

The detection loss is the sum of torchvision's four Faster R-CNN training losses for the ExDark boxes (mapped to COCO classes). The detector stays frozen: no parameter is updated and its batch-norm layers stay in inference mode, so only the enhancer learns. Images are downscaled to at most 512 px on the longer side for training (the detector resizes them to its usual 800 px internally, as at evaluation), with random horizontal flips. `--max-steps 25` writes `timing.json` to estimate run time. `--seed` repeats a run with different training randomness (the λ = 100 result is seeds 0, 1 and 2).

Phase 2(c) ablations are flags on `train.py`: `--n-iter {4,8,16}`, `--channels {16,32,64}`, `--depth {5,7,9}`, `--lr`, `--optimizer {adam,adamw}`, `--image-size {128,256}`, `--exp-level`, and the loss weights `--w-spa --w-exp --w-col --w-tv`. Each run changes one setting from the official ones, for example:

```bash
python train.py --data data/sice_part1 --out runs/phase2c/exp0.4 --seed 0 --epochs 100 --exp-level 0.4
python train.py --data data/sice_part1 --out runs/phase2c/no_col --seed 0 --epochs 100 --w-col 0
python train.py --data data/sice_part1 --out runs/phase2c_arch/ch64 --seed 0 --epochs 100 --channels 64
```

## Things we found while implementing (worth mentioning in the report)

- **Paper and official code use different loss weights.** The paper states W_col = 0.5 and W_A = 20; the official training script uses 5 (colour), 10 (exposure) and 200 (illumination smoothness). We default to the code values, since we validate against the code's released weights.
- **The official colour-constancy loss differs from the paper's equation.** It takes the square root of the sum of squared pairwise differences rather than the plain sum. We follow the code, and add a tiny epsilon so the gradient stays finite on grayscale images (ExDark has some).
- **The paper's own PSNR/SSIM numbers are on SICE Part 2, not LOL.** LOL numbers for Zero-DCE come from later papers. Running the official weights through our `evaluate.py` gives a like-for-like reference on any test set, which is the main reproduction check.
- **The curve is written with the opposite sign in the code**: `x + r * (x^2 - x)` is the paper's `x + alpha * x * (1 - x)` with `alpha = -r`. Same model.
