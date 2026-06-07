"""
Create the animated denoising GIF in the EXACT style of the reference notebook
(Chinese-character project, "Step 13").

Mirrors the reference convention:
  * frames named frame_{step:03d}.png in animation_frames/
  * increasing num_inference_steps (0,2,4,...,50); step 0 -> 1 step (pure-ish noise)
  * frames resized to 256x256
  * GIF: duration=150 ms/frame, loop=0  ->  diffusion_process.gif
  * companion 4-col process grid -> diffusion_process_grid.png
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from diffusers import UNet2DModel, DPMSolverMultistepScheduler

from yi_diffusion_lib import sample_images  # noqa: F401  (kept for parity/imports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/full", help="dir with unet/ + scheduler/")
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frames-dir", default="animation_frames")
    ap.add_argument("--gif", default="diffusion_process.gif")
    ap.add_argument("--grid", default="diffusion_process_grid.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet2DModel.from_pretrained(os.path.join(args.run, "unet")).to(device)
    model.eval()
    sched = DPMSolverMultistepScheduler.from_pretrained(
        os.path.join(args.run, "scheduler")
    )
    os.makedirs(args.frames_dir, exist_ok=True)

    @torch.no_grad()
    def generate(num_steps):
        gen = torch.Generator(device=device).manual_seed(args.seed)
        x = torch.randn(1, 1, args.image_size, args.image_size,
                        device=device, generator=gen)
        sched.set_timesteps(num_steps)
        for t in sched.timesteps:
            noise_pred = model(x, t).sample
            x = sched.step(noise_pred, t, x).prev_sample
        x = (x / 2 + 0.5).clamp(0, 1).cpu()[0]
        from torchvision.transforms.functional import to_pil_image
        return to_pil_image(x).convert("RGB")

    print("Generating denoising frames...")
    frames = []
    for step in range(0, args.num_steps + 1, 2):
        current = 1 if step == 0 else step
        img = generate(current)
        img.save(os.path.join(args.frames_dir, f"frame_{step:03d}.png"))
        frames.append(img)

    print("Creating GIF animation...")
    frames_resized = [f.resize((256, 256)) for f in frames]
    frames_resized[0].save(
        args.gif, save_all=True, append_images=frames_resized[1:],
        optimize=False, duration=150, loop=0,
    )
    print(f"Animation saved to {args.gif}")

    # Companion grid (same helper logic as reference)
    def create_process_grid(frames, num_to_show=8):
        if len(frames) <= num_to_show:
            sel = frames
        else:
            idx = np.linspace(0, len(frames) - 1, num_to_show, dtype=int)
            sel = [frames[i] for i in idx]
        w, h = 256, 256
        sel = [f.resize((w, h)) for f in sel]
        cols = min(4, num_to_show)
        rows = (num_to_show + cols - 1) // cols
        grid = Image.new("RGB", (w * cols, h * rows), "white")
        for i, f in enumerate(sel):
            grid.paste(f, ((i % cols) * w, (i // cols) * h))
        return grid

    create_process_grid(frames).save(args.grid)
    print(f"Process grid saved to {args.grid}")


if __name__ == "__main__":
    main()
