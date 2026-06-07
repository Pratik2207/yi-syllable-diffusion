"""
Generate images from a trained run and compute FID against the real dataset.

Uses pytorch-fid (Inception-V3 features). Sample count and `dims` are held
constant across runs so the Q1 dataset-size comparison is fair.

Example:
    python fid_eval.py --run runs/full --real data --n 512
"""
import argparse
import json
import os

import torch
from diffusers import UNet2DModel, DPMSolverMultistepScheduler

from yi_diffusion_lib import sample_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/full")
    ap.add_argument("--real", default="data")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--dims", type=int, default=2048)
    ap.add_argument("--fid-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet2DModel.from_pretrained(os.path.join(args.run, "unet")).to(device)
    sched = DPMSolverMultistepScheduler.from_pretrained(
        os.path.join(args.run, "scheduler"))

    gen_dir = os.path.join(args.run, "generated")
    os.makedirs(gen_dir, exist_ok=True)
    print(f"[{args.run}] generating {args.n} images for FID...")
    imgs = sample_images(model, sched, n=args.n, image_size=args.image_size,
                         steps=args.steps, device=device, seed=args.seed, batch=32)
    for i, im in enumerate(imgs):
        im.save(os.path.join(gen_dir, f"gen_{i:04d}.png"))

    from pytorch_fid import fid_score
    fid = fid_score.calculate_fid_given_paths(
        [args.real, gen_dir], batch_size=args.fid_batch, device=device,
        dims=args.dims, num_workers=0,
    )
    print(f"[{args.run}] FID = {fid:.3f}")
    with open(os.path.join(args.run, "fid.json"), "w") as f:
        json.dump({"run": args.run, "n_gen": args.n, "dims": args.dims,
                   "fid": fid}, f, indent=2)


if __name__ == "__main__":
    main()
