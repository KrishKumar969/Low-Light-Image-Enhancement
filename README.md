# Fixing the Detection Gap in Zero-DCE

CS/CE 351/363 Artificial Intelligence project. Phase 1 reproduces Zero-DCE (Guo et al., CVPR 2020) from scratch and checks it against the authors' released model. Phase 2 adds a detection-aware loss, a night-time vehicle-detection case study against vanilla YOLOv8, and a hyperparameter/architecture study.

## Status

| Phase 1 step | State |
|---|---|
| DCE-Net, iterative curve, four zero-reference losses | Done, `zerodce/` |
| Training script (official settings, all ablation knobs as flags) | Done, `train.py` |
| Inference with our checkpoints or the official `Epoch99.pth` | Done, `enhance.py` |
| PSNR / SSIM / NIQE evaluation + gamma and CLAHE baselines | Done, `evaluate.py` |
| Our network gives identical outputs to the official code with the official weights; losses match the official training script | Verified, `tests/test_official_parity.py` |
| ExDark detection evaluation with a frozen COCO-pretrained Faster R-CNN (mAP, AP50, per-class detection counts) | Done, `detect_eval.py` |
| Train on SICE Part 1 (3 seeds) and compare with the official model | To run on Colab, `notebooks/phase1_colab.ipynb` |
| Reproduce the LIME-Eval detection drop on ExDark | To run on Colab (needs ExDark) |

## Layout

```
zerodce/model.py      DCE-Net (configurable channels / depth / curve iterations)
zerodce/losses.py     spatial consistency, exposure, colour constancy, illumination smoothness
zerodce/data.py       image-folder dataset and image I/O
zerodce/baselines.py  gamma correction, CLAHE
zerodce/methods.py    one interface for all enhancement methods
zerodce/exdark.py     ExDark annotation and split parsing
zerodce/detection.py  frozen detector, mAP and detection counts
train.py              training
enhance.py            enhance a folder of images
evaluate.py           image-quality metrics for Zero-DCE checkpoints and the baselines
detect_eval.py        detection accuracy on ExDark before vs after enhancement
tests/                unit tests, plus parity checks against the official code (run after cloning it)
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

It reports COCO mAP, AP50 and, per class, how many ground-truth objects were found at confidence >= 0.5. Use `--classes car bicycle motorbike bus` for the night-traffic study, `--detector frcnn` for the original Faster R-CNN, and `--limit 50` for a quick check. LIME-Eval reported 35.0 → 34.0 mAP with its own detector setup, so our absolute numbers will differ; what we are reproducing is the direction of the change (Zero-DCE lowering detection accuracy).

Phase 2(c) ablations are flags on `train.py`: `--n-iter {4,8,16}`, `--channels {16,32,64}`, `--depth {5,7,9}`, `--lr`, `--optimizer {adam,adamw}`, `--image-size {128,256}`, and the loss weights `--w-spa --w-exp --w-col --w-tv`.

## Things we found while implementing (worth mentioning in the report)

- **Paper and official code use different loss weights.** The paper states W_col = 0.5 and W_A = 20; the official training script uses 5 (colour), 10 (exposure) and 200 (illumination smoothness). We default to the code values, since we validate against the code's released weights.
- **The official colour-constancy loss differs from the paper's equation.** It takes the square root of the sum of squared pairwise differences rather than the plain sum. We follow the code, and add a tiny epsilon so the gradient stays finite on grayscale images (ExDark has some).
- **The paper's own PSNR/SSIM numbers are on SICE Part 2, not LOL.** LOL numbers for Zero-DCE come from later papers. Running the official weights through our `evaluate.py` gives a like-for-like reference on any test set, which is the main reproduction check.
- **The curve is written with the opposite sign in the code**: `x + r * (x^2 - x)` is the paper's `x + alpha * x * (1 - x)` with `alpha = -r`. Same model.
