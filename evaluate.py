"""Evaluate an enhancement method: PSNR/SSIM against references (paired), NIQE optionally.

Paired:   python evaluate.py --low LOL/eval15/low --high LOL/eval15/high --method zerodce --weights runs/seed0/epoch_200.pt
Unpaired: python evaluate.py --low ExDark/images --method zerodce --weights ... --niqe
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from zerodce.data import list_images, load_image, save_image
from zerodce.methods import METHODS, build_enhancer


def to_hwc(t: torch.Tensor) -> np.ndarray:
    return t.clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True, help="folder of low-light inputs")
    p.add_argument("--high", help="folder of normal-light references with matching file names")
    p.add_argument("--method", choices=METHODS, default="zerodce")
    p.add_argument("--weights")
    p.add_argument("--gamma", type=float, default=2.2)
    p.add_argument("--niqe", action="store_true", help="also compute NIQE (needs pyiqa)")
    p.add_argument("--save-dir", help="optionally save enhanced images here")
    p.add_argument("--out", help="CSV of per-image scores; a .json summary is written next to it")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    try:
        enhance = build_enhancer(args.method, args.weights, args.gamma, args.device)
    except ValueError as e:
        raise SystemExit(str(e))
    niqe = None
    if args.niqe:
        import pyiqa
        niqe = pyiqa.create_metric("niqe", device=args.device)

    refs = {}
    if args.high:
        refs = {path.stem: path for path in list_images(args.high)}

    rows = []
    for path in tqdm(list_images(args.low)):
        out = enhance(load_image(path))
        row = {"image": path.name}
        if args.high:
            if path.stem not in refs:
                raise SystemExit(f"no reference for {path.name} in {args.high}")
            ref = load_image(refs[path.stem])
            a, b = to_hwc(out), to_hwc(ref)
            row["psnr"] = peak_signal_noise_ratio(b, a, data_range=1.0)
            row["ssim"] = structural_similarity(b, a, data_range=1.0, channel_axis=2)
        if niqe is not None:
            row["niqe"] = float(niqe(out.unsqueeze(0).to(args.device)).item())
        if args.save_dir:
            save_image(out, Path(args.save_dir) / f"{path.stem}.png")
        rows.append(row)

    metrics = [k for k in ("psnr", "ssim", "niqe") if k in rows[0]]
    summary = {"method": args.method, "weights": args.weights, "n_images": len(rows)}
    for k in metrics:
        vals = np.array([r[k] for r in rows])
        summary[k] = float(vals.mean())
        summary[f"{k}_std"] = float(vals.std())
    print(json.dumps(summary, indent=2))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image"] + metrics)
            writer.writeheader()
            writer.writerows(rows)
        out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
