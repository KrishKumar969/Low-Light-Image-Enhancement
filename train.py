"""Train Zero-DCE from scratch. Defaults follow the official implementation."""
import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from zerodce import DCENet, LossWeights, ZeroDCELoss
from zerodce.data import UnpairedImageFolder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder of low-light training images (SICE Part 1)")
    p.add_argument("--out", required=True, help="run directory for checkpoints and logs")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=0.1)
    p.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--n-iter", type=int, default=8)
    p.add_argument("--w-spa", type=float, default=1.0)
    p.add_argument("--w-exp", type=float, default=10.0)
    p.add_argument("--w-col", type=float, default=5.0)
    p.add_argument("--w-tv", type=float, default=200.0)
    p.add_argument("--exp-level", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-cache", action="store_true", help="re-read images from disk every epoch instead of caching in RAM")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", help="path to a last.pt checkpoint to continue from")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    dataset = UnpairedImageFolder(args.data, args.image_size, cache=not args.no_cache)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"),
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"{len(dataset)} training images, {len(loader)} iterations/epoch, device={args.device}")

    model = DCENet(args.channels, args.depth, args.n_iter).to(args.device)
    print(f"DCE-Net {model.config()}: {sum(p.numel() for p in model.parameters()):,} parameters")
    weights = LossWeights(args.w_spa, args.w_exp, args.w_col, args.w_tv)
    criterion = ZeroDCELoss(weights, exp_level=args.exp_level).to(args.device)
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=args.device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    log_path = out / "train_log.csv"
    new_log = not (args.resume and log_path.exists())
    log_file = open(log_path, "a" if not new_log else "w", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["epoch", "total", "spa", "exp", "col", "tv", "seconds"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        sums = {"total": 0.0, "spa": 0.0, "exp": 0.0, "col": 0.0, "tv": 0.0}
        t0 = time.time()
        for low in tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            low = low.to(args.device, non_blocking=True)
            enhanced, A = model(low)
            loss, terms = criterion(low, enhanced, A)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            sums["total"] += loss.item()
            for k, v in terms.items():
                sums[k] += v

        n = len(loader)
        means = {k: v / n for k, v in sums.items()}
        secs = time.time() - t0
        log.writerow([epoch] + [f"{means[k]:.6f}" for k in ["total", "spa", "exp", "col", "tv"]] + [f"{secs:.1f}"])
        log_file.flush()
        print(f"epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in means.items()) + f" ({secs:.0f}s)")

        ckpt = {
            "config": model.config(), "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "epoch": epoch, "loss_weights": asdict(weights),
        }
        torch.save(ckpt, out / "last.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({k: ckpt[k] for k in ("config", "state_dict", "epoch")}, out / f"epoch_{epoch:03d}.pt")

    log_file.close()


if __name__ == "__main__":
    main()
