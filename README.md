# Fixing the Detection Gap in Zero-DCE

CS/CE 351/363 Artificial Intelligence project. Phase 1 reproduces Zero-DCE (Guo et al., CVPR 2020) from scratch and checks it against the authors' released model. Phase 2 adds a detection-aware loss, a night-time vehicle-detection case study against vanilla YOLOv8, and a hyperparameter/architecture study.

## Status

| Phase 1 step | State |
|---|---|
| DCE-Net, iterative curve, four zero-reference losses | Done, `zerodce/` |
| Training script (official settings, all ablation knobs as flags) | Done, `train.py` |
| Inference with our checkpoints or the official `Epoch99.pth` | Done, `enhance.py` |
| PSNR / SSIM / NIQE evaluation + gamma and CLAHE baselines | Done, `evaluate.py` |
| Train on SICE Part 1 (3 seeds) and compare with the official model | To run on Colab, `notebooks/phase1_colab.ipynb` |
| Reproduce the LIME-Eval detection drop on ExDark (frozen Faster R-CNN) | Next |

## Layout

```
zerodce/model.py      DCE-Net (configurable channels / depth / curve iterations)
zerodce/losses.py     spatial consistency, exposure, colour constancy, illumination smoothness
zerodce/data.py       image-folder dataset and image I/O
zerodce/baselines.py  gamma correction, CLAHE
train.py              training
enhance.py            enhance a folder of images
evaluate.py           metrics for Zero-DCE checkpoints and the baselines
tests/                checks, including that our network matches the official forward pass exactly
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest
```

There is no NVIDIA GPU on the local machine, so training runs on Colab or Kaggle (open `notebooks/phase1_colab.ipynb`). The code also runs on CPU, which is fine for tests and for enhancing a few images.

## Data and official code

| What | Where | Put it in |
|---|---|---|
| Official code + pretrained `Epoch99.pth` + test images | https://github.com/Li-Chongyi/Zero-DCE | `third_party/Zero-DCE` |
| SICE Part 1 training images | Download link in the official repo's README ("train_data") | `data/sice_part1/` |
| LOL (485 train / 15 test pairs) | https://daooshee.github.io/BMVC2018website/ | `data/LOL/eval15/{low,high}` |
| ExDark (7,363 images, 12 classes) | https://github.com/cs-chan/Exclusively-Dark-Image-Dataset | `data/ExDark/` |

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

Phase 2(c) ablations are flags on `train.py`: `--n-iter {4,8,16}`, `--channels {16,32,64}`, `--depth {5,7,9}`, `--lr`, `--optimizer {adam,adamw}`, `--image-size {128,256}`, and the loss weights `--w-spa --w-exp --w-col --w-tv`.

## Things we found while implementing (worth mentioning in the report)

- **Paper and official code use different loss weights.** The paper states W_col = 0.5 and W_A = 20; the official training script uses 5 (colour), 10 (exposure) and 200 (illumination smoothness). We default to the code values, since we validate against the code's released weights.
- **The official colour-constancy loss differs from the paper's equation.** It takes the square root of the sum of squared pairwise differences rather than the plain sum. We follow the code, and add a tiny epsilon so the gradient stays finite on grayscale images (ExDark has some).
- **The paper's own PSNR/SSIM numbers are on SICE Part 2, not LOL.** LOL numbers for Zero-DCE come from later papers. Running the official weights through our `evaluate.py` gives a like-for-like reference on any test set, which is the main reproduction check.
- **The curve is written with the opposite sign in the code**: `x + r * (x^2 - x)` is the paper's `x + alpha * x * (1 - x)` with `alpha = -r`. Same model.
