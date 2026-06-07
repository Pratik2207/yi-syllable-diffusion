"""
Train the Yi-syllable diffusion model and save a sample grid.

Local-evidence config (4 GB GTX 1650): 64 px, compact UNet, AMP, batch 16.
Run experiments with --subset to support the Q1 dataset-size study.

Example:
    python yi_train.py --data data --epochs 10 --image-size 64 --out runs/full
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers.optimization import get_cosine_schedule_with_warmup

from yi_diffusion_lib import (
    LocalDataset, build_unet, make_schedulers, make_grid, sample_images,
)


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    ds = LocalDataset(args.data, args.image_size, subset=args.subset, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                    num_workers=args.workers)
    print(f"[{args.out}] dataset={len(ds)} images, batch={args.batch}, "
          f"steps/epoch={len(dl)}, device={device}")

    model = build_unet(args.image_size, base=args.base, deep=args.deep).to(device)
    train_sched, infer_sched = make_schedulers(
        prediction_type=args.prediction_type, zero_snr=not args.no_zero_snr)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lr_sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=args.warmup, num_training_steps=len(dl) * args.epochs
    )
    use_amp = args.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.out}] UNet params: {n_params/1e6:.1f}M")

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for step, clean in enumerate(dl):
            clean = clean.to(device)
            noise = torch.randn_like(clean)
            bs = clean.shape[0]
            t = torch.randint(0, train_sched.config.num_train_timesteps, (bs,),
                              device=device).long()
            noisy = train_sched.add_noise(clean, noise, t)
            # Target depends on prediction_type (epsilon -> noise, v_prediction -> velocity)
            if train_sched.config.prediction_type == "v_prediction":
                target = train_sched.get_velocity(clean, noise, t)
            else:
                target = noise
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(noisy, t).sample
                loss = F.mse_loss(pred, target)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            lr_sched.step()
            running += loss.item()
        avg = running / len(dl)
        print(f"[{args.out}] epoch {epoch+1}/{args.epochs}  loss={avg:.4f}  "
              f"elapsed={time.time()-t0:.0f}s")

    # Save model (diffusers format) + schedulers
    model.save_pretrained(os.path.join(args.out, "unet"))
    infer_sched.save_pretrained(os.path.join(args.out, "scheduler"))

    # Save a 4x4 sample grid
    imgs = sample_images(model, infer_sched, n=16, image_size=args.image_size,
                         steps=args.infer_steps, device=device, seed=args.seed)
    make_grid(imgs, 4, 4).save(os.path.join(args.out, "samples.png"))
    print(f"[{args.out}] saved samples.png and model. total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/full")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--infer-steps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="enable fp16 autocast (can NaN on Turing)")
    ap.add_argument("--prediction-type", default="v_prediction",
                    choices=["v_prediction", "epsilon"])
    ap.add_argument("--no-zero-snr", action="store_true", help="disable zero terminal SNR")
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())
