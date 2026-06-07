"""Generate yi_diffusion.ipynb (Colab-ready, end-to-end)."""
import json

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


# ----------------------------------------------------------------------------- #
md(r"""# Yi Syllable Diffusion 🔤➡️🌫️➡️🔤

An **unconditional diffusion model (DDPM)** that learns to generate images of
**Yi script syllables** (Unicode block `U+A000`–`U+A48C`, 1,165 glyphs).

This notebook is adapted from the *Chinese-character glyffuser* reference project
and re-targeted for Yi script. It runs **end-to-end on a free Colab T4 GPU** and
also locally on Windows (`D:\YI scipt Diffusion`).

**Pipeline:** render glyphs from the `NotoSansYi-Regular` font → train a U-Net DDPM
→ sample → visualise the denoising trajectory as a GIF → evaluate (FID + real-vs-generated).

> **Research questions** (full answers in `research_report.md`, summarised inline):
> - **Q1** How much data is needed for high-quality Yi glyphs?
> - **Q2** Does diffusion work well on Yi script — are samples meaningful?
> - **Q3** Which architecture / noise-schedule changes helped?
""")

md(r"""## 1. Setup

Installs pinned dependencies. On Colab this also gives you the CUDA build of
PyTorch automatically (the runtime ships it).
""")

code(r"""
# Colab: run this once. Locally (venv 'YI Diff'): deps are already installed.
import sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    !pip -q install "diffusers==0.31.0" "accelerate==1.1.1" "huggingface_hub==0.26.2" imageio matplotlib scipy pytorch-fid safetensors
""")

md(r"""## 2. Paths — works on Colab *and* locally

The three inputs we need are `NotoSansYi-Regular.ttf`, `Yi-names.txt`, and a place
to write the `data/` image folder. The cell below auto-detects the environment.

**On Colab**, either (a) upload the font + names file with the upload widget, or
(b) mount Google Drive and point `BASE` at a folder that contains them.
""")

code(r"""
import os, sys
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    BASE = "/content/yi_diffusion"
    os.makedirs(BASE, exist_ok=True)
    os.chdir(BASE)
    need = [f for f in ("NotoSansYi-Regular.ttf", "Yi-names.txt") if not os.path.exists(f)]
    if need:
        # --- Option A: upload the missing files ---
        from google.colab import files
        print("Please upload:", need)
        up = files.upload()
        # --- Option B (comment A, uncomment this): mount Drive ---
        # from google.colab import drive; drive.mount("/content/drive")
        # BASE = "/content/drive/MyDrive/yi_diffusion"; os.chdir(BASE)
else:
    BASE = r"D:\YI scipt Diffusion"      # local working directory
    os.chdir(BASE)

FONT_PATH  = os.path.join(BASE, "NotoSansYi-Regular.ttf")
NAMES_PATH = os.path.join(BASE, "Yi-names.txt")
DATA_DIR   = os.path.join(BASE, "data")
print("BASE     =", BASE)
print("font ok  =", os.path.exists(FONT_PATH))
print("names ok =", os.path.exists(NAMES_PATH))
""")

md(r"""## 3. Build the image dataset from the font

There is no pre-made image dataset — exactly like the reference notebook, we
*render* every glyph. We parse `Yi-names.txt` (lines like
`U+A000 ꀀ\tkYiSyllableName\tYI SYLLABLE IT`) and draw each code point centred on a
white canvas with PIL. Unsupported / blank glyphs are skipped.
""")

code(r"""
import re, json
from PIL import Image, ImageDraw, ImageFont

IMAGE_SIZE = 64   # 64 px is T4- and 4GB-friendly. Set 128 for the reference scale.

def parse_yi_names(path):
    rows, pat = [], re.compile(r"U\+([0-9A-Fa-f]+)\s+\S+\s+kYiSyllableName\s+(.+?)\s*$")
    for line in open(path, encoding="utf-8"):
        m = pat.search(line)
        if m:
            rows.append((int(m.group(1), 16), m.group(1).upper(), m.group(2).strip()))
    return rows

def create_image(ch, font, size, y_offset=-8):
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    b = d.textbbox((0, 0), ch, font=font)
    tw, th = b[2]-b[0], b[3]-b[1]
    d.text(((size-tw)/2 - b[0], (size-th)/2 - b[1] + y_offset), ch, fill="black", font=font)
    return img

def is_supported(ch, font, size):
    a = create_image(ch, font, size); u = create_image("�", font, size)
    return a.tobytes() != u.tobytes() and a.getbbox() is not None

def build_dataset(names, font_path, out, size, font_size=None):
    os.makedirs(out, exist_ok=True)
    font = ImageFont.truetype(font_path, font_size or int(size*0.78))
    rows, meta, skipped = parse_yi_names(names), [], 0
    for cp, hexc, cap in rows:
        ch = chr(cp)
        if not is_supported(ch, font, size):
            skipped += 1; continue
        create_image(ch, font, size).save(os.path.join(out, f"{hexc}.png"))
        meta.append({"file_name": f"{hexc}.png", "unicode": hexc, "caption": cap})
    with open(os.path.join(out, "metadata.jsonl"), "w", encoding="utf-8") as f:
        for m in meta: f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"Rendered {len(meta)} glyphs (skipped {skipped}) -> {out}")
    return meta

meta = build_dataset(NAMES_PATH, FONT_PATH, DATA_DIR, IMAGE_SIZE)
""")

code(r"""
# Peek at a few real glyphs
import random
def make_grid(images, rows, cols):
    w, h = images[0].size
    g = Image.new("RGB", (cols*w, rows*h), "white")
    for i, im in enumerate(images): g.paste(im, ((i%cols)*w, (i//cols)*h))
    return g
paths = sorted(p for p in os.listdir(DATA_DIR) if p.endswith(".png"))
prev = [Image.open(os.path.join(DATA_DIR, p)).convert("RGB") for p in random.sample(paths, 24)]
make_grid(prev, 3, 8)
""")

md(r"""## 4. Dataset class & config

Grayscale (1-channel) glyphs, resized and normalised to `[-1, 1]`. The optional
`subset` argument supports the **Q1** dataset-size study.
""")

code(r"""
import torch, torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from dataclasses import dataclass

def normalize_neg_one_to_one(x): return x*2 - 1

class LocalDataset(Dataset):
    def __init__(self, folder, image_size, subset=None, seed=0):
        self.paths = sorted(Path(folder).rglob("*.png"))
        assert self.paths, f"No images in {folder}"
        if subset and subset < len(self.paths):
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(self.paths), generator=g)[:subset].tolist()
            self.paths = [self.paths[i] for i in idx]
        self.tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(),
                             T.Lambda(normalize_neg_one_to_one)])
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("L"))

@dataclass
class Config:
    image_size: int = IMAGE_SIZE
    train_batch_size: int = 16     # 32+ on T4; 16 fits a 4GB local GPU
    num_epochs: int = 10           # <-- hard constraint
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 200
    base_channels: int = 64        # 128 + deep=True for reference scale
    deep: bool = False             # True => 6-level reference-style U-Net (use @128px)
    infer_steps: int = 50
    seed: int = 0
    output_dir: str = "runs/full"

config = Config()
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| image_size:", config.image_size)
""")

md(r"""## 5. Model — U-Net 2D + noise-schedule choices

> **Q3 — architecture & noise-schedule decisions (summary; full before/after
> evidence in `research_report.md`).** Versus the reference we changed four things:
> 1. **Zero-terminal-SNR + v-prediction** (the single most important change). The
>    reference's epsilon-prediction on a standard schedule has *non-zero* signal at
>    the last timestep, so the model never learns to paint the true bright-white
>    background — samples come out on a grey haze. Rescaling betas to zero terminal
>    SNR and predicting **velocity** forces a correct mean and yields *crisp
>    black-on-white* glyphs. We literally went from **pure-noise / grey** samples to
>    clean glyphs with this change.
> 2. **Sampler that clips x₀.** Naively reusing the reference's DPM-Solver without
>    sample clipping *diverged to noise* on this pixel-space model. We sample with
>    **DDIM, `timestep_spacing="trailing"`, `clip_sample=True`** — the matching
>    sampler for a zero-SNR model — clean in ~50 steps.
> 3. **Cosine (`squaredcos_cap_v2`) betas** — less time at extreme noise, sharper
>    strokes within the 10-epoch budget.
> 4. **`layers_per_block=2`** (reference used 1) and a **resolution-matched depth**:
>    compact 4-level U-Net at 64 px; a 6-level `base=128` "deep" config reproduces
>    the reference capacity at 128 px on a T4. One mid-level self-attention block is
>    kept (cheap global layout); attention at every level was not worth the memory.
""")

code(r"""
from diffusers import UNet2DModel, DDPMScheduler, DDIMScheduler

def build_unet(image_size, base=64, deep=False):
    if deep:
        ch = (base, base, base*2, base*2, base*4, base*4)
        down = ("DownBlock2D",)*4 + ("AttnDownBlock2D", "DownBlock2D")
        up   = ("UpBlock2D", "AttnUpBlock2D") + ("UpBlock2D",)*4
    else:
        ch = (base, base*2, base*2, base*4)
        down = ("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D")
        up   = ("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D")
    return UNet2DModel(sample_size=image_size, in_channels=1, out_channels=1,
                       layers_per_block=2, block_out_channels=ch,
                       down_block_types=down, up_block_types=up)

model = build_unet(config.image_size, config.base_channels, config.deep).to(device)
print(f"U-Net params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# Zero-terminal-SNR + v-prediction recipe (cosine betas). This is the key fix for
# crisp black-on-white glyphs (see Q3). Inference: DDIM, trailing spacing, clipping.
train_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                                prediction_type="v_prediction", rescale_betas_zero_snr=True,
                                clip_sample=False)
infer_scheduler = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                                prediction_type="v_prediction", rescale_betas_zero_snr=True,
                                timestep_spacing="trailing", clip_sample=True)
""")

md(r"""## 6. Training loop

Plain PyTorch loop with **fp16 autocast** (keeps memory low so it fits a 4 GB GPU
and is fast on a T4). Predicts the noise ε and minimises MSE — standard DDPM.
""")

code(r"""
import torch.nn.functional as F
from diffusers.optimization import get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

# fp32 by default: it is rock-solid. fp16 autocast can produce NaN losses on
# Turing GPUs (incl. the Colab T4) for diffusion U-Nets. At 64 px fp32 is fast
# and fits easily. Flip USE_AMP=True only if you raise resolution on Ampere+.
USE_AMP = False

def train(model, config, data_dir, subset=None, verbose=True):
    ds = LocalDataset(data_dir, config.image_size, subset=subset, seed=config.seed)
    dl = DataLoader(ds, batch_size=config.train_batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    lr_sched = get_cosine_schedule_with_warmup(opt, config.lr_warmup_steps,
                                               len(dl)*config.num_epochs)
    use_amp = USE_AMP and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(config.num_epochs):
        model.train(); running = 0.0
        bar = tqdm(dl, desc=f"epoch {epoch+1}/{config.num_epochs}", disable=not verbose)
        for clean in bar:
            clean = clean.to(device)
            noise = torch.randn_like(clean)
            t = torch.randint(0, 1000, (clean.size(0),), device=device).long()
            noisy = train_scheduler.add_noise(clean, noise, t)
            target = (train_scheduler.get_velocity(clean, noise, t)
                      if train_scheduler.config.prediction_type == "v_prediction" else noise)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.mse_loss(model(noisy, t).sample, target)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); lr_sched.step()
            running += loss.item(); bar.set_postfix(loss=f"{loss.item():.3f}")
        if verbose: print(f"epoch {epoch+1}: avg loss {running/len(dl):.4f}")
    return model

model = train(model, config, DATA_DIR)

os.makedirs(config.output_dir, exist_ok=True)
model.save_pretrained(os.path.join(config.output_dir, "unet"))
infer_scheduler.save_pretrained(os.path.join(config.output_dir, "scheduler"))
print("saved ->", config.output_dir)
""")

md(r"""## 7. Sample from the trained model""")

code(r"""
@torch.no_grad()
def sample_images(model, scheduler, n=16, steps=50, seed=0, batch=16):
    model.eval(); out = []
    while len(out) < n:
        b = min(batch, n-len(out))
        g = torch.Generator(device=device).manual_seed(seed+len(out))
        x = torch.randn(b, 1, config.image_size, config.image_size, device=device, generator=g)
        scheduler.set_timesteps(steps)
        for t in scheduler.timesteps:
            x = scheduler.step(model(x, t).sample, t, x).prev_sample
        x = (x/2 + 0.5).clamp(0, 1).cpu()
        out += [T.functional.to_pil_image(im).convert("RGB") for im in x]
    return out[:n]

samples = sample_images(model, infer_scheduler, n=16, steps=config.infer_steps, seed=config.seed)
grid = make_grid(samples, 4, 4)
os.makedirs(os.path.join(config.output_dir, "samples"), exist_ok=True)
grid.save(os.path.join(config.output_dir, "samples", "samples.png"))
grid
""")

md(r"""## 8. Visualise denoising vs #steps (reference "Step 12" style)""")

code(r"""
from PIL import ImageFont
def make_labeled_grid(images, prompt, steps, font_size=18, margin=10):
    w, h = images[0].size
    font = ImageFont.load_default()
    total_w, total_h = w*len(images), h + margin + font_size
    grid = Image.new("RGB", (total_w, total_h + margin + font_size), "white")
    d = ImageDraw.Draw(grid)
    d.text((margin, margin//2), f'Prompt: "{prompt}"', fill="black", font=font)
    for i, (im, s) in enumerate(zip(images, steps)):
        x, y = i*w, margin + font_size
        grid.paste(im, (x, y))
        d.text((x + w//3, y + h + 1), f"steps:{s}", fill="black", font=font)
    return grid

step_list = [1, 2, 3, 5, 10, 20, 50]
imgs = [sample_images(model, infer_scheduler, n=1, steps=s, seed=0)[0] for s in step_list]
lg = make_labeled_grid(imgs, "Unconditional Yi syllable", step_list)
lg.save(os.path.join(config.output_dir, "diffusion_steps_visualization.png")); lg
""")

md(r"""## 9. Animated denoising GIF — *exact* reference style

Same conventions as the Chinese-character notebook's "Step 13": frames named
`frame_{step:03d}.png`, increasing inference steps `0,2,…,50` (step 0 ≈ noise),
frames resized to 256×256, GIF at **150 ms/frame, infinite loop**, plus a 4-column
process grid.
""")

code(r"""
import numpy as np, imageio.v2 as imageio
os.makedirs("animation_frames", exist_ok=True)
num_inference_steps, seed = 50, 42
frames = []
for step in tqdm(range(0, num_inference_steps + 1, 2), desc="frames"):
    cur = 1 if step == 0 else step
    img = sample_images(model, infer_scheduler, n=1, steps=cur, seed=seed)[0]
    img.save(os.path.join("animation_frames", f"frame_{step:03d}.png"))
    frames.append(img)

frames_resized = [f.resize((256, 256)) for f in frames]
frames_resized[0].save("diffusion_process.gif", save_all=True,
                       append_images=frames_resized[1:], optimize=False,
                       duration=150, loop=0)
print("saved diffusion_process.gif")

def create_process_grid(frames, num_to_show=8):
    idx = np.linspace(0, len(frames)-1, num_to_show, dtype=int)
    sel = [frames[i].resize((256, 256)) for i in idx]
    cols = 4; rows = (num_to_show + cols - 1)//cols
    g = Image.new("RGB", (256*cols, 256*rows), "white")
    for i, f in enumerate(sel): g.paste(f, ((i%cols)*256, (i//cols)*256))
    return g
create_process_grid(frames).save("diffusion_process_grid.png")
print("saved diffusion_process_grid.png")
""")

md(r"""## 10. Evaluation

### 10a. Real vs generated (Q2)
""")

code(r"""
def label_strip(width, text, height=26):
    s = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(s).text((8, 4), text, fill="black", font=ImageFont.load_default())
    return s

real = [Image.open(os.path.join(DATA_DIR, p)).convert("RGB").resize(
            (config.image_size, config.image_size))
        for p in random.sample(paths, 16)]
gen = sample_images(model, infer_scheduler, n=16, steps=config.infer_steps, seed=7)
rg, gg = make_grid(real, 2, 8), make_grid(gen, 2, 8)
W = rg.width
parts = [label_strip(W, "REAL (NotoSansYi)"), rg,
         label_strip(W, "GENERATED (diffusion)"), gg]
canvas = Image.new("RGB", (W, sum(p.height for p in parts)), "white")
y = 0
for p in parts: canvas.paste(p, (0, y)); y += p.height
canvas.save("real_vs_generated.png"); canvas
""")

md(r"""### 10b. FID (lower is better)

FID compares Inception features of real vs generated sets. With ~1k images it is
noisy in absolute terms but reliable for *relative* comparison (used in Q1). We
hold the generated count and `dims` constant across runs.
""")

code(r"""
from pytorch_fid import fid_score
gen_dir = os.path.join(config.output_dir, "generated")
os.makedirs(gen_dir, exist_ok=True)
for i, im in enumerate(sample_images(model, infer_scheduler, n=512, steps=config.infer_steps, seed=123, batch=32)):
    im.save(os.path.join(gen_dir, f"gen_{i:04d}.png"))
fid = fid_score.calculate_fid_given_paths([DATA_DIR, gen_dir], batch_size=16,
                                          device=device, dims=2048, num_workers=0)
print(f"FID (full dataset, {config.num_epochs} epochs) = {fid:.2f}")
""")

md(r"""## 11. Q1 — How much data do we need?

Trains the **same** model on increasing subsets and measures FID. This is the
small/fast version of `run_experiments.py`. Skip if you are short on Colab time.

> **Finding (full table & curves in `research_report.md`).** With the fixed
> v-prediction recipe, FID falls **monotonically** with dataset size —
> 116→306, 291→209, 582→151, 1165→**109** — steeply at first then with diminishing
> returns (the "knee" is ~500–600 glyphs). Pixel-space fidelity/coverage agree and
> diversity rises. Because every Yi syllable is *unique*, more glyphs buy *coverage
> of the stroke vocabulary* rather than per-class repetition.
""")

code(r"""
RUN_Q1 = False  # set True to run the (multi-train) study
if RUN_Q1:
    import json as _json
    results = []
    for n in [116, 291, 582, 1165]:
        m = build_unet(config.image_size, config.base_channels, config.deep).to(device)
        m = train(m, config, DATA_DIR, subset=(None if n >= 1165 else n), verbose=False)
        gdir = f"runs/size_{n}/generated"; os.makedirs(gdir, exist_ok=True)
        for i, im in enumerate(sample_images(m, infer_scheduler, n=512, steps=50, seed=123, batch=32)):
            im.save(os.path.join(gdir, f"g_{i:04d}.png"))
        f = fid_score.calculate_fid_given_paths([DATA_DIR, gdir], 16, device, 2048, num_workers=0)
        results.append({"size": n, "fid": f}); print(n, "->", round(f, 2))
        del m; torch.cuda.empty_cache()
    _json.dump(results, open("results_q1.json", "w"), indent=2)
    print(results)
""")

md(r"""## 12. Export for Hugging Face

See `huggingface_upload_guide.md` for the full walkthrough.
""")

code(r"""
from diffusers import DDPMPipeline
pipeline = DDPMPipeline(unet=model, scheduler=infer_scheduler)
pipeline.save_pretrained("yi-syllable-diffusion")
print("Saved pipeline -> ./yi-syllable-diffusion (ready to push to the Hub)")
# from huggingface_hub import notebook_login; notebook_login()
# pipeline.push_to_hub("<your-username>/yi-syllable-diffusion")
""")

md(r"""## 13. Research answers (summary)

**Q1 — Dataset size.** Quality improves monotonically with data and then sees
diminishing returns: FID 116→**306**, 291→**209**, 582→**151**, 1165→**109**. The
practical knee is ~500–600 glyphs; the full 1,165 gives the best fidelity and
diversity. Pixel-space metrics agree. See `assets/fid_vs_size.png` &
`assets/samples_by_size.png`.

**Q2 — Does diffusion work on Yi?** Yes. Generated samples reproduce the Yi stroke
grammar — vertical stems, hooks, dots, box motifs — as crisp black ink on white,
closely matching the font renders (`assets/real_vs_generated.png`). Full-model
fidelity (gen→real NN ≈ 13.0) is near the real-set spacing; diversity (≈16.9)
indicates varied, non-collapsed output. A minority of samples are slightly malformed
(expected at 64 px / 10 epochs / 4 GB).

**Q3 — Architecture / schedule changes (decisive).** The naive reference recipe
(ε-prediction + DPM-Solver, no clipping) produced **pure noise**. Two changes fixed
it: (1) a **clipping DDIM** sampler (noise → glyphs), and (2) **v-prediction + zero
terminal SNR** (grey haze → crisp black-on-white), which drove FID to **108.6**.
Cosine betas, `layers_per_block=2`, and a resolution-matched U-Net gave further
gains. Full before/after evidence in `research_report.md`.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}

with open("yi_diffusion.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"Wrote yi_diffusion.ipynb with {len(cells)} cells")
