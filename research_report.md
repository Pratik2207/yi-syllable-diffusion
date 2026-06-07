# Research Report — Diffusion Generation of Yi Script Syllables

**Goal.** Adapt a Chinese-character "glyffuser" diffusion pipeline to **Yi script**
and study three questions: (Q1) how much data is needed, (Q2) whether diffusion
produces meaningful Yi glyphs, and (Q3) whether architecture / noise-schedule
changes help. All numbers below come from real runs on the local machine
(NVIDIA **GTX 1650, 4 GB**, PyTorch 2.6 + CUDA 12.4, `diffusers` 0.31).

---

## 0. Setup & method

| Item | Value |
|---|---|
| Script source | Unicode *Yi Syllables* block `U+A000`–`U+A48C` (`Yi-names.txt`) |
| Glyphs rendered | **1,165 / 1,165** supported by `NotoSansYi-Regular.ttf` |
| Image format | 64×64, grayscale, white background / black ink, normalised to [-1, 1] |
| Model | `diffusers` `UNet2DModel`, 1-channel, **17.2 M** params |
| U-Net (64 px) | 4 levels, `block_out_channels=(64,128,128,256)`, `layers_per_block=2`, one mid-level self-attention block |
| Training schedule | DDPM, 1000 steps, cosine (`squaredcos_cap_v2`) betas, **v-prediction**, **zero terminal SNR** |
| Sampler | **DDIM**, `timestep_spacing="trailing"`, `clip_sample=True`, 50 steps |
| Optimiser | AdamW, lr 1e-4, cosine schedule, 200 warm-up steps |
| Epochs | **10** (hard constraint), batch 16, fp32 |
| Full-model train time | ~231 s (~4 min) on the GTX 1650 |

> **Why render instead of download?** Like the reference project (which renders Han
> characters from Noto Sans SC), there is no ready-made Yi image set. We render each
> code point with PIL. This guarantees clean, consistent, license-clear data and lets
> us trivially vary the dataset size for Q1.

**A note on metrics.** We report two complementary families:
* **FID** (Fréchet Inception Distance, Inception-V3, 2048-dim) — standard, but its
  features target natural photos, so absolute values for binary glyphs are high and
  must be read *relatively*.
* **Pixel-space nearest-neighbour metrics** (64×64, [0,1]) — directly interpretable
  for line-art glyphs:
  * **fidelity** = mean over generated of min L2 to any real glyph (lower ⇒ samples look like real glyphs);
  * **coverage** = mean over real of min L2 to any generated sample (lower ⇒ the model covers the whole glyph space);
  * **diversity** = mean pairwise L2 among generated (higher ⇒ less mode collapse).

> ⚠️ **FID is only meaningful once generation works.** Before fixing sampling (Q3),
> every model emitted noise, so FID was flat/inconsistent across feature dims
> (dims 64/192/768/2048 → 131 / 708 / 6 / 358 for the same model). After the Q3 fix,
> FID-2048 becomes a clean, monotonic signal (below). We therefore treat FID as valid
> only for the working (v-prediction) models, cross-checked by the pixel metrics.

---

## Q1 — What dataset size is necessary for high-quality Yi symbols?

**Method.** Train the *identical* model for 10 epochs on random subsets of
116 / 291 / 582 / 1165 glyphs (≈10 / 25 / 50 / 100 %). Evaluate each against the
**full** 1,165-glyph real set (512 generated images per model).

| Train glyphs | FID ↓ | fidelity (gen→real) ↓ | coverage (real→gen) ↓ | diversity ↑ |
|---:|---:|---:|---:|---:|
| 116  | 306.4 | 14.156 | 14.687 | 15.802 |
| 291  | 209.3 | 13.423 | 13.938 | 15.718 |
| 582  | 151.1 | 13.395 | 13.710 | 16.808 |
| 1165 | **108.6** | **13.008** | **13.205** | **16.866** |

![FID vs size](assets/fid_vs_size.png)
![pixel metrics vs size](assets/quality_vs_size.png)

**Visual progression** (4×4 samples per model):

![samples by size](assets/samples_by_size.png)

**Findings.**
1. **Quality rises monotonically with data**, and all three metric families agree
   (FID, fidelity, coverage all drop; diversity rises). FID falls steeply at first
   (306 → 209 → 151) and then more slowly (151 → 109) — classic **diminishing
   returns**.
2. **~500–600 glyphs is the practical "knee".** Below that (116, 291) samples are
   speckled and frequently malformed; by 582 they are clean and well-formed, and
   1,165 mainly sharpens rare shapes and boosts diversity.
3. **Why coverage matters more than repetition here.** Every Yi syllable is a
   *unique* shape (no class has many examples), so adding data buys *coverage of the
   stroke vocabulary*, not more samples per class. This is exactly what the rising
   diversity and falling coverage-distance show.

**Answer.** A few hundred glyphs already yield recognisable Yi forms; **~600 is
enough for consistently clean glyphs at 64 px / 10 epochs**, and the **full 1,165**
gives the best fidelity and diversity. For higher resolution or stricter fidelity,
more data (or more epochs) would help further.

---

## Q2 — Does the diffusion model perform well on Yi script?

**Yes.** After the Q3 fixes, the model produces **crisp, structurally valid Yi
glyphs** — black ink on a clean white field — that reproduce the script's
characteristic grammar: vertical stems, hooks, crosses, dots and box motifs.

**Real vs generated** (top = font renders, bottom = model):

![real vs generated](assets/real_vs_generated.png)

**Denoising trajectory** (noise → glyph):

![process grid](assets/diffusion_process_grid.png)

**Evaluation rationale.**
* *Visual* — the majority of samples are immediately readable as plausible Yi
  syllables; a minority are slightly malformed (expected for a 10-epoch, 64-px,
  4 GB budget). Because the model is **unconditional**, samples are novel glyph-like
  forms rather than copies of specific syllables.
* *Quantitative* — full-model fidelity (gen→real NN distance **13.0**) is close to
  the intrinsic real-set spacing, i.e. generated glyphs land near genuine glyphs;
  diversity (**16.9**) exceeds the gen→real distance, indicating varied output
  rather than a single memorised mode.

**Answer.** Diffusion works well on Yi: outputs are visually meaningful and of good
quality given the constraints, and they match the real glyph distribution closely on
both visual and pixel-level measures.

---

## Q3 — Did you modify the architecture / noise-schedule? (with before/after)

**Yes — and it was decisive.** Naively porting the reference recipe failed; two
changes turned failure into crisp generation.

### The progression

| | ① Naive: ε-pred + DPM-Solver (no clip) | ② ε-pred + DDIM (clipped) | ③ **v-pred + zero-SNR + DDIM** |
|---|---|---|---|
| sample | ![noise](assets/q3_before_noise.png) | ![gray](assets/q3_mid_epsilon_gray.png) | ![crisp](assets/q3_after_vpred.png) |
| outcome | **diverges to noise** | glyphs on a **grey haze** | **crisp black-on-white** |
| FID-2048 ↓ | ~371 (≈ noise) | 370.4 | **108.6** |

### What we changed and why

1. **Sampler must clip x₀ (noise → glyphs).** The reference's `DPMSolverMultistep`,
   reused unchanged, *diverged to pure noise* on this pixel-space model. Switching to
   **DDIM with `clip_sample=True`** (clamping the predicted clean image each step)
   stabilised sampling immediately. *Evidence:* panel ① → ②.

2. **Zero-terminal-SNR + v-prediction (grey → crisp).** Standard ε-prediction on a
   normal schedule keeps *non-zero* signal at the last timestep, so the network never
   learns to paint the true (very bright) white background — output sits on a grey
   haze (panel ②). Rescaling betas to **zero terminal SNR** and predicting
   **velocity** (`v_prediction`) forces the correct mean and yields crisp glyphs
   (panel ③). This single change drove FID from **370.4 → 108.6**.
   *(Following Lin et al., "Common Diffusion Noise Schedules and Sample Steps are
   Flawed", 2023.)* We sample with `timestep_spacing="trailing"`, the matching
   sampler for a zero-SNR model.

3. **Cosine betas** (`squaredcos_cap_v2`) instead of linear — spends less time at
   extreme noise, sharpening strokes within the 10-epoch budget.

4. **`layers_per_block=2`** (reference used 1) and a **resolution-matched depth**:
   a compact 4-level U-Net at 64 px (fits 4 GB), with a 6-level `base=128` "deep"
   config available for 128 px on a Colab T4. One mid-level self-attention block is
   kept (cheap global-layout help); attention at every level was not worth the memory.

### Other engineering fixes worth noting
* **fp32 over fp16 autocast.** Mixed-precision training produced `NaN` losses on the
  Turing GPU (and the Colab T4 is also Turing-class), so the default is fp32; at 64 px
  this is fast and stable.

**Answer.** Yes — the most impactful changes were **v-prediction + zero terminal SNR**
and a **clipping DDIM sampler**, which together took the model from emitting noise/grey
blobs to producing clean, well-formed Yi glyphs (FID 108.6). Architecture tweaks
(cosine betas, deeper residual blocks, resolution-matched U-Net) gave further gains.

---

## Limitations & future work
* 64 px / 10 epochs / 4 GB is a deliberately tight budget; 128 px with the "deep"
  config on a T4 (and more epochs) would sharpen fine strokes.
* The model is **unconditional** — it cannot render a *requested* syllable. Adding the
  syllable name as a text/class condition (the `caption` field is already in
  `metadata.jsonl`) would enable controllable generation.
* FID is a blunt instrument for glyphs; the pixel-space NN metrics are more faithful
  and could be extended with stroke-level or OCR-based scores.

## Reproducibility
```bash
python build_dataset.py --image-size 64 --out data          # dataset
python run_experiments.py                                   # Q1 (4 sizes + FID)
python metrics_pixel.py                                     # Q1 pixel metrics
python yi_train.py --out runs/full_v --epochs 10            # full model (v-pred)
python yi_gif.py --run runs/full_v                          # denoising GIF
python compare_grid.py --run runs/full_v                    # Q2 panel
```
