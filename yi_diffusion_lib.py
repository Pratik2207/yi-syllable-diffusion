"""
Shared library for the Yi-syllable diffusion pipeline.

This mirrors the code embedded in yi_diffusion.ipynb so the same logic can be
run as standalone scripts (for local evidence generation) and in Colab.

Design notes (see research_report.md for full justification):
  * Unconditional DDPM, adapted from the Chinese-glyph "glyffuser" reference notebook.
  * UNet2DModel from `diffusers`, parametrised by image size + width so it fits
    both a 4 GB local GPU (compact 64 px config) and a Colab T4 (128 px config).
  * Training noise schedule: DDPM (1000 steps). Inference: DPMSolverMultistep
    (fast, high-quality few-step sampling) -- same split as the reference.
  * AMP (fp16 autocast) keeps memory low so the 64 px config trains on 4 GB.
"""
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from diffusers import UNet2DModel, DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def normalize_neg_one_to_one(img):
    return img * 2 - 1


class LocalDataset(Dataset):
    """Loads grayscale glyph PNGs, optionally restricted to a random subset.

    `subset` + `seed` support the Q1 "dataset size vs quality" experiment.
    """

    def __init__(self, folder, image_size, exts=("png",), subset=None, seed=0):
        super().__init__()
        self.image_size = image_size
        paths = []
        for ext in exts:
            paths.extend(
                p for p in Path(folder).rglob(f"*.{ext}") if p.suffix.lower() == f".{ext}"
            )
        paths = sorted(paths)
        assert paths, f"No images found in {folder}"
        if subset is not None and subset < len(paths):
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(paths), generator=g)[:subset].tolist()
            paths = [paths[i] for i in idx]
        self.paths = paths
        self.transform = T.Compose(
            [
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Lambda(normalize_neg_one_to_one),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("L")  # grayscale, 1 channel
        return self.transform(img)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_unet(image_size=64, base=64, deep=False):
    """Parametrised UNet2DModel.

    base=64, deep=False  -> compact model for 4 GB local GPU @ 64 px
    base=128, deep=True  -> reference-scale model for Colab T4 @ 128 px
    """
    if deep:
        block_out_channels = (base, base, base * 2, base * 2, base * 4, base * 4)
        down = ("DownBlock2D",) * 4 + ("AttnDownBlock2D", "DownBlock2D")
        up = ("UpBlock2D", "AttnUpBlock2D") + ("UpBlock2D",) * 4
    else:
        block_out_channels = (base, base * 2, base * 2, base * 4)
        down = ("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D")
        up = ("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D")
    return UNet2DModel(
        sample_size=image_size,
        in_channels=1,
        out_channels=1,
        layers_per_block=2,
        block_out_channels=block_out_channels,
        down_block_types=down,
        up_block_types=up,
    )


def make_schedulers(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                    prediction_type="v_prediction", zero_snr=True):
    """Schedulers for training and inference.

    Defaults implement the "zero terminal SNR + v-prediction" recipe
    (Lin et al., 2023). For high-contrast black-on-white glyphs this removes the
    grey-background artefact that plain epsilon-prediction produces, because the
    model is now forced to predict the true (very bright) mean at the final step.
    Inference uses DDIM with `timestep_spacing="trailing"` + sample clipping, which
    is the matching sampler for a zero-SNR model and works well in ~50 steps.
    """
    train_sched = DDPMScheduler(
        num_train_timesteps=num_train_timesteps, beta_schedule=beta_schedule,
        prediction_type=prediction_type, rescale_betas_zero_snr=zero_snr,
        clip_sample=False,
    )
    infer_sched = DDIMScheduler(
        num_train_timesteps=num_train_timesteps, beta_schedule=beta_schedule,
        prediction_type=prediction_type, rescale_betas_zero_snr=zero_snr,
        timestep_spacing="trailing", clip_sample=True,
    )
    return train_sched, infer_sched


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def make_grid(images, rows, cols):
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(images):
        grid.paste(im, ((i % cols) * w, (i // cols) * h))
    return grid


@torch.no_grad()
def sample_images(model, infer_sched, n=16, image_size=64, steps=50, device="cuda",
                  seed=0, batch=16):
    """Generate `n` grayscale glyph images as PIL.Image (white bg, black ink)."""
    model.eval()
    pil = []
    remaining = n
    while remaining > 0:
        b = min(batch, remaining)
        gen = torch.Generator(device=device).manual_seed(seed + len(pil))
        x = torch.randn(b, 1, image_size, image_size, device=device, generator=gen)
        infer_sched.set_timesteps(steps)
        for t in infer_sched.timesteps:
            noise_pred = model(x, t).sample
            x = infer_sched.step(noise_pred, t, x).prev_sample
        x = (x / 2 + 0.5).clamp(0, 1).cpu()
        for img in x:
            pil.append(T.functional.to_pil_image(img).convert("RGB"))
        remaining -= b
    return pil
