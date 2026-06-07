# Uploading the Yi Diffusion Model to the Hugging Face Hub

A complete, beginner-friendly walkthrough. If you have never pushed a model
before, follow every step in order — it takes about 15 minutes.

---

## 0. What you will end up with

A public (or private) repository like `https://huggingface.co/<your-username>/yi-syllable-diffusion`
containing:

```
yi-syllable-diffusion/
├── README.md                      <- the "model card" (shown on the model page)
├── model_index.json               <- written by diffusers .save_pretrained()
├── unet/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── scheduler/
    └── scheduler_config.json
```

Anyone can then generate Yi glyphs with three lines of code:

```python
from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("<your-username>/yi-syllable-diffusion").to("cuda")
image = pipe(num_inference_steps=50).images[0]
```

---

## 1. Create a Hugging Face account & access token

1. Sign up at <https://huggingface.co/join> (free).
2. Go to **Settings → Access Tokens** (<https://huggingface.co/settings/tokens>).
3. Click **New token**, name it `yi-diffusion-upload`, set the role to **Write**.
4. Copy the token (starts with `hf_...`). Treat it like a password — never commit it to git.

---

## 2. Install the tools

```bash
pip install -U huggingface_hub diffusers
```

Log in once on your machine (paste the token when prompted):

```bash
huggingface-cli login
```

On Colab, instead run:

```python
from huggingface_hub import notebook_login
notebook_login()
```

---

## 3. Save the trained model in diffusers format

If you trained with this repo's notebook/scripts you already have a `runs/full/unet`
and `runs/full/scheduler`. Wrap them into a single pipeline folder so the repo is
self-contained and `from_pretrained` works out of the box:

```python
from diffusers import DDPMPipeline, UNet2DModel, DPMSolverMultistepScheduler

unet = UNet2DModel.from_pretrained("runs/full/unet")
scheduler = DPMSolverMultistepScheduler.from_pretrained("runs/full/scheduler")

pipeline = DDPMPipeline(unet=unet, scheduler=scheduler)
pipeline.save_pretrained("yi-syllable-diffusion")   # local folder to upload
```

> Tip: a `DDPMPipeline` accepts any compatible scheduler. We ship the fast
> `DPMSolverMultistepScheduler` so 50-step sampling looks good out of the box.

---

## 4. Write a model card (`README.md`)

The `README.md` inside the repo folder **is** the model card. Put this file at
`yi-syllable-diffusion/README.md`. The top block (YAML "front-matter") powers the
tags, license and the "Use in Diffusers" widget on the Hub.

```markdown
---
license: apache-2.0
tags:
  - diffusion
  - unconditional-image-generation
  - ddpm
  - diffusers
  - yi-script
library_name: diffusers
pipeline_tag: unconditional-image-generation
---

# Yi Syllable Diffusion

An unconditional DDPM that generates images of **Yi script syllables**
(Unicode block U+A000–U+A48C). Trained on 1,165 glyphs rendered from the
`NotoSansYi-Regular` font.

## Usage

\```python
from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("<your-username>/yi-syllable-diffusion").to("cuda")
img = pipe(num_inference_steps=50).images[0]
img.save("yi.png")
\```

## Training data
1,165 grayscale 64×64 (or 128×128) PNGs, one per Yi syllable, rendered with PIL
from `NotoSansYi-Regular.ttf`.

## Training procedure
- Architecture: `UNet2DModel` (diffusers), 1-channel in/out.
- Noise schedule: cosine-beta DDPM (1000 steps) for training.
- Sampler: `DPMSolverMultistepScheduler`, 50 steps.
- Optimizer: AdamW, lr 1e-4, cosine LR warmup.
- Epochs: 10.

## Limitations
Unconditional — you cannot ask for a specific syllable. Output quality depends on
training resolution and dataset size (see the research report).

## License
Model weights: Apache-2.0. The Noto fonts are licensed under the SIL Open Font License.
```

Replace `<your-username>`.

---

## 5. Push to the Hub

### Option A — Python (recommended, works on Colab)

```python
from huggingface_hub import HfApi, create_repo

repo_id = "<your-username>/yi-syllable-diffusion"
create_repo(repo_id, repo_type="model", private=False, exist_ok=True)

HfApi().upload_folder(
    folder_path="yi-syllable-diffusion",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Add Yi syllable diffusion model",
)
print(f"Done: https://huggingface.co/{repo_id}")
```

### Option B — `push_to_hub` directly from the pipeline

```python
pipeline.push_to_hub("<your-username>/yi-syllable-diffusion")
```

### Option C — git CLI

```bash
huggingface-cli repo create yi-syllable-diffusion --type model
git clone https://huggingface.co/<your-username>/yi-syllable-diffusion
cp -r yi-syllable-diffusion-local/* yi-syllable-diffusion/
cd yi-syllable-diffusion
git lfs install
git add .
git commit -m "Add Yi syllable diffusion model"
git push
```

> `.safetensors`/`.bin` weights are tracked by **git-lfs** automatically on the Hub.

---

## 6. Verify

1. Open `https://huggingface.co/<your-username>/yi-syllable-diffusion`.
2. Confirm the model card renders and `unet/` + `scheduler/` are present.
3. Test the round-trip in a fresh environment:

```python
from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("<your-username>/yi-syllable-diffusion")
pipe(num_inference_steps=50).images[0].save("test.png")
```

---

## 7. (Optional) Upload samples & GIF to the card

Add images to the repo and reference them in the model card so the page is visual:

```python
HfApi().upload_file(path_or_fileobj="diffusion_process.gif",
                    path_in_repo="diffusion_process.gif",
                    repo_id=repo_id, repo_type="model")
```

Then in the card: `![denoising](diffusion_process.gif)`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `401 Unauthorized` | Re-run `huggingface-cli login`; ensure token role is **Write**. |
| Weights missing on Hub | You uploaded the wrong folder — upload the one containing `model_index.json`. |
| `from_pretrained` can't find scheduler | Use `pipeline.save_pretrained(...)` (not just `unet.save_pretrained`). |
| Large file rejected | Run `git lfs install` before `git add` (Option C only). |
| Want it private | `create_repo(..., private=True)`. |
