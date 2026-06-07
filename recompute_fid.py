"""Recompute FID for each run at multiple Inception feature dims (reuses saved
generated images). Lower dims are better-conditioned for small/atypical datasets."""
import json
import torch
from pytorch_fid import fid_score

device = "cuda" if torch.cuda.is_available() else "cpu"
SIZES = [116, 291, 582, 1165]
DIMS = [64, 192, 768, 2048]
REAL = "data"

table = {}
for n in SIZES:
    gen = f"runs/size_{n}/generated"
    table[n] = {}
    for d in DIMS:
        fid = fid_score.calculate_fid_given_paths([REAL, gen], batch_size=16,
                                                  device=device, dims=d, num_workers=0)
        table[n][d] = round(fid, 2)
        print(f"size {n:5d}  dims {d:4d}  FID {fid:.2f}", flush=True)

json.dump(table, open("results_q1_multidim.json", "w"), indent=2)
print("\nSummary (rows=size, cols=dims):")
print("size  " + "  ".join(f"d{d}" for d in DIMS))
for n in SIZES:
    print(f"{n:5d} " + "  ".join(f"{table[n][d]:7.1f}" for d in DIMS))
