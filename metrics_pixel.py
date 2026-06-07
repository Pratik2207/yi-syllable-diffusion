"""
Domain-appropriate quality metrics for Yi glyph generation.

Inception-FID is unreliable for binary glyph images (its features target natural
photos; we observed non-monotonic, inconsistent FID across feature dims). Instead
we measure quality directly in pixel space (64x64 grayscale, values in [0,1]):

  * fidelity   = mean over generated of  min L2 distance to ANY real glyph
                 -> "does each sample look like a genuine Yi glyph?" (lower better)
  * coverage   = mean over real of       min L2 distance to ANY generated sample
                 -> "does the model cover the whole Yi glyph space?"  (lower better)
  * diversity  = mean pairwise L2 distance among generated samples
                 -> mode-collapse detector (higher = more varied)

These three together (≈ precision / recall / variety) characterise generation
quality and are directly interpretable for line-art glyphs.
"""
import json
import os

import numpy as np
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZES = [116, 291, 582, 1165]
REAL = "data"
IMG = 64


def load_dir(folder, limit=None):
    paths = sorted(p for p in os.listdir(folder) if p.endswith(".png"))
    if limit:
        paths = paths[:limit]
    arr = []
    for p in paths:
        im = Image.open(os.path.join(folder, p)).convert("L").resize((IMG, IMG))
        arr.append(np.asarray(im, dtype=np.float32) / 255.0)
    t = torch.from_numpy(np.stack(arr)).reshape(len(arr), -1).to(DEVICE)
    return t


def min_dist(a, b, chunk=64):
    """For each row in a, min L2 distance to any row in b."""
    out = torch.empty(a.shape[0], device=a.device)
    for i in range(0, a.shape[0], chunk):
        d = torch.cdist(a[i:i + chunk], b)  # (chunk, |b|)
        out[i:i + chunk] = d.min(dim=1).values
    return out


def main():
    real = load_dir(REAL)
    print(f"real set: {real.shape[0]} glyphs")
    results = []
    for n in SIZES:
        gen = load_dir(f"runs/size_{n}/generated")
        fidelity = min_dist(gen, real).mean().item()
        coverage = min_dist(real, gen).mean().item()
        # diversity: mean pairwise distance on a random subset (cap cost)
        idx = torch.randperm(gen.shape[0])[:256]
        dpair = torch.cdist(gen[idx], gen[idx])
        diversity = dpair[dpair > 0].mean().item()
        results.append({"size": n, "fidelity": round(fidelity, 3),
                        "coverage": round(coverage, 3),
                        "diversity": round(diversity, 3)})
        print(f"size {n:5d}  fidelity {fidelity:6.3f}  coverage {coverage:6.3f}  "
              f"diversity {diversity:6.3f}", flush=True)

    json.dump(results, open("results_q1_pixel.json", "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["size"] for r in results]
    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    ax1.plot(xs, [r["coverage"] for r in results], "o-", color="#c0392b",
             label="coverage (real→gen, lower=better)")
    ax1.plot(xs, [r["fidelity"] for r in results], "s--", color="#2c3e50",
             label="fidelity (gen→real, lower=better)")
    ax1.set_xlabel("Training dataset size (# Yi glyphs)")
    ax1.set_ylabel("mean nearest-neighbour L2 (64×64, [0,1])")
    ax1.set_title("Q1: Glyph quality vs dataset size (64 px, 10 epochs)")
    ax1.grid(alpha=0.3)
    ax1.legend()
    plt.tight_layout()
    plt.savefig("assets/quality_vs_size.png", dpi=120)
    print("Saved assets/quality_vs_size.png and results_q1_pixel.json")


if __name__ == "__main__":
    main()
