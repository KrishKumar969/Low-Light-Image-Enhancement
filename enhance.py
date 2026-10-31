"""Enhance a folder (or a single image) with a trained or official Zero-DCE checkpoint."""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from zerodce import load_model
from zerodce.data import list_images, load_image, save_image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, help="our .pt checkpoint or the official Epoch99.pth")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model = load_model(args.weights, map_location=args.device).to(args.device)
    src = Path(args.input)
    paths = [src] if src.is_file() else list_images(src)
    root = src.parent if src.is_file() else src

    with torch.no_grad():
        for path in tqdm(paths):
            enhanced, _ = model(load_image(path).unsqueeze(0).to(args.device))
            save_image(enhanced[0], (Path(args.output) / path.relative_to(root)).with_suffix(".png"))


if __name__ == "__main__":
    main()
