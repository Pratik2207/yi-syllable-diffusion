"""
Build a side-by-side 'real vs generated' comparison image for Q2.

Top block: real Yi glyphs (ground truth renders).
Bottom block: model-generated samples.
"""
import argparse
import os
import random

import torch
from PIL import Image, ImageDraw, ImageFont
from diffusers import UNet2DModel, DPMSolverMultistepScheduler

from yi_diffusion_lib import sample_images


def label_strip(width, text, height=28, font_path=None):
    strip = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(strip)
    font = ImageFont.truetype(font_path, 20) if font_path else ImageFont.load_default()
    d.text((8, 4), text, fill="black", font=font)
    return strip


def tile(images, cols):
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(images):
        grid.paste(im, ((i % cols) * w, (i // cols) * h))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/full")
    ap.add_argument("--real", default="data")
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="assets/real_vs_generated.png")
    args = ap.parse_args()

    n = args.cols * args.rows
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Real
    paths = sorted(p for p in os.listdir(args.real) if p.endswith(".png"))
    random.seed(args.seed)
    real = [Image.open(os.path.join(args.real, p)).convert("RGB")
            .resize((args.image_size, args.image_size))
            for p in random.sample(paths, n)]

    # Generated
    model = UNet2DModel.from_pretrained(os.path.join(args.run, "unet")).to(device)
    sched = DPMSolverMultistepScheduler.from_pretrained(
        os.path.join(args.run, "scheduler"))
    gen = sample_images(model, sched, n=n, image_size=args.image_size,
                        steps=args.steps, device=device, seed=args.seed)

    real_grid = tile(real, args.cols)
    gen_grid = tile(gen, args.cols)
    W = real_grid.width
    parts = [label_strip(W, "REAL (rendered from NotoSansYi-Regular)"),
             real_grid,
             label_strip(W, "GENERATED (diffusion model)"),
             gen_grid]
    total_h = sum(p.height for p in parts)
    canvas = Image.new("RGB", (W, total_h), "white")
    y = 0
    for p in parts:
        canvas.paste(p, (0, y))
        y += p.height
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
