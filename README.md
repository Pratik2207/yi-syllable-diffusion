# 🌫️ Yi Syllable Diffusion

> An unconditional **diffusion model (DDPM)** that learns to draw **Yi script
> syllables** — the 1,165 glyphs of the Unicode *Yi Syllables* block
> (`U+A000`–`U+A48C`) — from pure noise.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)
![diffusers](https://img.shields.io/badge/🤗%20diffusers-0.31-yellow)
![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab)
![License](https://img.shields.io/badge/License-Apache--2.0-green)

<p align="center">
  <img src="assets/diffusion_process.gif" width="220" alt="denoising animation"><br>
  <em>Noise → Yi glyph: the reverse diffusion process (DDIM, 50 steps).</em>
</p>

---

## ✨ What is this?

Yi (ꆈꌠ) is a syllabic script used by the Yi people of southwest China. This project
adapts a Chinese-glyph "glyffuser" pipeline to Yi script: it **renders** every Yi
syllable from a font, **trains** a U-Net diffusion model to generate glyph images,
and **samples** brand-new glyph-like forms — plus tools to evaluate quality and
animate the denoising process.

| Real glyphs (font) | Generated glyphs (model) |
|---|---|
| ![real](assets/real_samples.png) | ![generated](assets/generated_samples.png) |

A direct side-by-side:

![real vs generated](assets/real_vs_generated.png)

---

## 🚀 Quick start

### Option A — Google Colab (zero setup)
Open **`yi_diffusion.ipynb`** in Colab, set the runtime to **GPU (T4)**, and run all
cells. Upload `NotoSansYi-Regular.ttf` + `Yi-names.txt` when prompted (or mount Drive).
The notebook renders the dataset, trains for 10 epochs, samples, and writes a GIF.

### Option B — Local (Windows / Linux, NVIDIA GPU)
```bash
# 1. create the environment
python -m venv "YI Diff"
"YI Diff\Scripts\activate"          # Windows  (Linux: source "YI Diff/bin/activate")

# 2. install a CUDA build of torch, then the rest
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 3. build the dataset (renders 1,165 glyphs from the font)
python build_dataset.py --image-size 64 --out data

# 4. train (10 epochs, ~4 min on a GTX 1650) + sample
python yi_train.py --data data --out runs/full --epochs 10 --image-size 64

# 5. animate the denoising process + compare real vs generated
python yi_gif.py     --run runs/full
python compare_grid.py --run runs/full --out assets/real_vs_generated.png
```

> 💡 Paths work both locally (`D:\YI scipt Diffusion`) and on Colab — the notebook
> auto-detects the environment.

---

## 🧠 How it works

```
Yi-names.txt ──▶ render with NotoSansYi-Regular ──▶ data/*.png (1,165 glyphs)
                                                        │
                                                        ▼
                            ┌──────────────────────────────────────────┐
   noise  x_T  ──────────▶  │  U-Net 2D  (ε/​v-prediction, DDPM training) │  ──▶ x_0  glyph
                            └──────────────────────────────────────────┘
                                 reverse diffusion (DDIM, 50 steps)
```

* **Dataset** — there is no pre-made image set; we *render* each Yi code point onto a
  white 64×64 canvas with PIL (`build_dataset.py`), exactly as the Chinese reference
  project renders Han characters. 1,165/1,165 glyphs are supported by the font.
* **Model** — `diffusers` `UNet2DModel`, 1-channel, ~17 M params. Compact 4-level
  config at 64 px (fits a 4 GB GPU); a 6-level `base=128` "deep" config matches the
  reference scale for 128 px on a T4.
* **Noise schedule** — cosine betas with **zero terminal SNR** and **v-prediction**;
  this is what makes the output *crisp black-on-white* instead of a grey haze.
* **Sampler** — **DDIM**, `timestep_spacing="trailing"`, `clip_sample=True`, 50 steps.

See **[research_report.md](research_report.md)** for the full architecture rationale
and ablations.

---

## 📊 Results & research findings

### Q1 · How much data do you need?
Quality improves steeply with dataset size, then sees diminishing returns. FID
(lower = better) drops from **306 → 109** as the training set grows 116 → 1,165:

| Train glyphs | FID ↓ | gen→real dist ↓ | coverage ↓ | diversity ↑ |
|---:|---:|---:|---:|---:|
| 116  | 306.4 | 14.16 | 14.69 | 15.80 |
| 291  | 209.3 | 13.42 | 13.94 | 15.72 |
| 582  | 151.1 | 13.40 | 13.71 | 16.81 |
| 1165 | **108.6** | **13.01** | **13.21** | **16.87** |

<p align="center"><img src="assets/fid_vs_size.png" width="440"></p>

The visual jump is just as clear — speckled/malformed at 116 glyphs, clean and
well-formed at 1,165:

<p align="center"><img src="assets/samples_by_size.png" width="320"></p>

### Q2 · Does diffusion work on Yi script?
**Yes.** Generated samples reproduce the Yi stroke grammar — vertical stems, hooks,
crosses, dots, boxes — as crisp black ink on white, closely matching real renders.
(See the real-vs-generated panel above.)

### Q3 · Did changing the architecture / schedule help?
**Critically.** The naive reference recipe (ε-prediction + DPM-Solver, no clipping)
produced **pure noise**. Two changes fixed it:

| | ① Naive ε + DPM-Solver | ② ε + DDIM (clipped) | ③ **v-pred + zero-SNR + DDIM** |
|---|---|---|---|
| | ![noise](assets/q3_before_noise.png) | ![gray](assets/q3_mid_epsilon_gray.png) | ![crisp](assets/q3_after_vpred.png) |
| Result | diverges to noise | glyphs on grey haze | **crisp black-on-white** |

Full numbers, losses, and method details are in **[research_report.md](research_report.md)**.

---

## 📁 Repository layout

```
yi_diffusion.ipynb            # ⭐ Colab-ready, end-to-end notebook
build_dataset.py              # render Yi glyphs from the font
yi_diffusion_lib.py           # dataset, U-Net, schedulers, sampler (shared)
yi_train.py                   # training script (10 epochs)
yi_gif.py                     # denoising GIF (reference style)
compare_grid.py               # real-vs-generated panel
fid_eval.py / metrics_pixel.py# evaluation (FID + pixel-space NN metrics)
run_experiments.py            # Q1 dataset-size study
requirements.txt              # pinned versions
research_report.md            # Q1/Q2/Q3 with tables + figures
huggingface_upload_guide.md   # publish the model to the 🤗 Hub
assets/                       # figures & GIFs used above
```

---

## 🤗 Publish your model
A complete first-timer's walkthrough lives in
**[huggingface_upload_guide.md](huggingface_upload_guide.md)** — create the repo,
write a model card, and `push_to_hub` in a few lines.

---

## 🙏 Acknowledgements
* Pipeline adapted from a Chinese-character "glyffuser" diffusion project.
* Glyphs rendered from **Noto Sans Yi** (SIL Open Font License).
* Built with 🤗 [diffusers](https://github.com/huggingface/diffusers) and PyTorch.

## License
Code & model weights: **Apache-2.0**. The Noto fonts are under the **SIL OFL**.
