"""Phase 2: detection-aware fine-tuning of Zero-DCE.

Starts from trained weights (normally the official Epoch99.pth) and fine-tunes DCE-Net on ExDark's train split with
    total loss = the four Zero-DCE losses + lambda_det * (training loss of a frozen COCO-pretrained Faster R-CNN)
The detector's weights never change; it only passes gradients back into the enhancer. lambda_det = 0 is the
control: same images and schedule, without the detection loss (its value is still logged every 10th step).

python finetune_det.py --images data/ExDark/images --annotations data/ExDark/annotations \
    --split-file data/ExDark/imageclasslist.txt --init third_party/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth \
    --lambda-det 1 --out runs/phase2/lam1
"""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train import seed_everything
from zerodce import LossWeights, ZeroDCELoss, load_model
from zerodce.detection import DETECTORS, DetectionLoss
from zerodce.exdark import ExDarkDetectionSet, build_samples, collate_lists

ZERO_DCE_TERMS = ["spa", "exp", "col", "tv"]
DET_TERMS = ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="ExDark image root")
    p.add_argument("--annotations", required=True, help="ExDark annotation root")
    p.add_argument("--split-file", required=True, help="imageclasslist.txt (training uses the train split only)")
    p.add_argument("--init", required=True, help="weights to start from (official Epoch99.pth or our checkpoint)")
    p.add_argument("--out", required=True, help="run directory for checkpoints and logs")
    p.add_argument("--lambda-det", type=float, default=1.0, help="weight of the detection loss (0 = control run)")
    p.add_argument("--detector", choices=list(DETECTORS), default="frcnn_v2")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=0.1)
    p.add_argument("--train-size", type=int, default=512, help="downscale so the longer side is at most this")
    p.add_argument("--no-flip", action="store_true", help="disable random horizontal flips")
    p.add_argument("--w-spa", type=float, default=1.0)
    p.add_argument("--w-exp", type=float, default=10.0)
    p.add_argument("--w-col", type=float, default=5.0)
    p.add_argument("--w-tv", type=float, default=200.0)
    p.add_argument("--exp-level", type=float, default=0.6)
    p.add_argument("--amp", action="store_true", help="run the detector in mixed precision (CUDA only; faster on T4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=50, help="print running losses every N steps")
    p.add_argument("--limit", type=int, help="only the first N training images, for quick checks")
    p.add_argument("--max-steps", type=int,
                   help="stop after N steps and write timing.json (seconds per step), for estimating run time")
    p.add_argument("--resume", help="path to a last.pt checkpoint to continue from")
    p.add_argument("--random-detector", action="store_true", help=argparse.SUPPRESS)  # tests: no weight download
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    amp = args.amp and args.device.startswith("cuda")
    autocast_device = "cuda" if args.device.startswith("cuda") else "cpu"

    samples, missing = build_samples(args.images, args.annotations, args.split_file, "train")
    if missing:
        print(f"warning: {missing} train images have no annotation file and were skipped")
    samples = samples[: args.limit] if args.limit else samples
    if not samples:
        raise SystemExit("no annotated train images found; check --images/--annotations/--split-file")
    dataset = ExDarkDetectionSet(samples, args.train_size, flip=not args.no_flip)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate_lists,
        num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"),
        generator=torch.Generator().manual_seed(args.seed), persistent_workers=args.num_workers > 0,
    )
    print(f"{len(dataset)} ExDark train images, {len(loader)} steps/epoch, lambda_det={args.lambda_det:g}, "
          f"device={args.device}, amp={amp}")

    model = load_model(args.init, map_location=args.device).to(args.device).train()
    weights = LossWeights(args.w_spa, args.w_exp, args.w_col, args.w_tv)
    criterion = ZeroDCELoss(weights, exp_level=args.exp_level).to(args.device)
    det_loss = DetectionLoss(args.detector, args.device, pretrained=not args.random_detector)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=args.device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    columns = ["total"] + ZERO_DCE_TERMS + ["det"] + DET_TERMS
    log_path = out / "train_log.csv"
    new_log = not (args.resume and log_path.exists())
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["epoch"] + columns + ["skipped_steps", "seconds"])

    # With lambda_det = 0 the detection loss is not optimised; it is still measured every 10th step for the log.
    det_every = 1 if args.lambda_det > 0 else 10
    step, step_times = 0, []
    for epoch in range(start_epoch, args.epochs + 1):
        sums, n_steps, n_det, skipped = dict.fromkeys(columns, 0.0), 0, 0, 0
        t0 = t_prev = time.time()
        for images, boxes, labels in loader:
            images = [x.to(args.device, non_blocking=True) for x in images]
            # Images differ in size, so DCE-Net runs on each one; the Zero-DCE losses are averaged over the batch.
            enhanced, zl, zterms = [], 0.0, dict.fromkeys(ZERO_DCE_TERMS, 0.0)
            for x in images:
                e, A = model(x[None])
                loss_i, terms = criterion(x[None], e, A)
                zl = zl + loss_i / len(images)
                for k, v in terms.items():
                    zterms[k] += v / len(images)
                enhanced.append(e[0].clamp(0, 1))  # evaluation also feeds the detector the clamped image

            loss, dterms = zl, None
            if step % det_every == 0:
                with torch.autocast(autocast_device, enabled=amp), torch.set_grad_enabled(args.lambda_det > 0):
                    dl, dterms = det_loss(enhanced, boxes, labels)
                if args.lambda_det > 0:
                    loss = zl + args.lambda_det * dl.float()

            if not torch.isfinite(loss):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                step += 1
                t_prev = time.time()
                if args.max_steps and step >= args.max_steps:
                    break
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            sums["total"] += float(loss.detach())
            for k, v in zterms.items():
                sums[k] += v
            if dterms is not None:
                n_det += 1
                sums["det"] += sum(dterms.values())
                for k in DET_TERMS:
                    sums[k] += dterms[k]
            n_steps += 1
            step += 1
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            # Wall time per step, including data loading, so the run-time estimate is realistic.
            step_times.append(time.time() - t_prev)
            t_prev = time.time()

            if args.log_every and n_steps % args.log_every == 0:
                det = f"{sums['det'] / n_det:.4f}" if n_det else "n/a"
                rate = sum(step_times[-args.log_every:]) / len(step_times[-args.log_every:])
                left = (len(loader) - n_steps) * rate / 60
                print(f"epoch {epoch} step {n_steps}/{len(loader)}: total={sums['total'] / n_steps:.4f} "
                      f"det={det} ({rate:.2f}s/step, ~{left:.0f} min left in epoch)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break

        means = {k: sums[k] / max(n_steps, 1) for k in ["total"] + ZERO_DCE_TERMS}
        means.update({k: sums[k] / n_det if n_det else float("nan") for k in ["det"] + DET_TERMS})
        secs = time.time() - t0
        log.writerow([epoch] + [f"{means[k]:.6f}" for k in columns] + [skipped, f"{secs:.1f}"])
        log_file.flush()
        print(f"epoch {epoch}: " + ", ".join(f"{k}={means[k]:.4f}" for k in ["total", "exp", "det"])
              + f", skipped {skipped} ({secs / 60:.1f} min)", flush=True)

        ckpt = {"config": model.config(), "state_dict": model.state_dict(), "epoch": epoch}
        torch.save({**ckpt, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "loss_weights": asdict(weights), "lambda_det": args.lambda_det}, out / "last.pt")
        torch.save(ckpt, out / f"epoch_{epoch:03d}.pt")
        if args.max_steps and step >= args.max_steps:
            break

    log_file.close()
    if args.max_steps:
        timed = step_times[3:] or step_times  # the first steps include CUDA warm-up
        timing = {"sec_per_step": sum(timed) / len(timed), "steps_per_epoch": len(loader),
                  "batch_size": args.batch_size, "amp": amp, "lambda_det": args.lambda_det}
        (out / "timing.json").write_text(json.dumps(timing, indent=2))
        print(f"timing: {timing['sec_per_step']:.2f} s/step -> "
              f"{timing['sec_per_step'] * len(loader) / 60:.1f} min per epoch")


if __name__ == "__main__":
    main()
