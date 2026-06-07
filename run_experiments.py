"""
Q1 experiment driver: train on increasing dataset subsets and measure FID.

Each (train, fid) pair runs in its own subprocess so GPU memory is fully
released between runs (important on a 4 GB card). Produces:
  * runs/size_<N>/...           per-run model, samples.png, fid.json
  * assets/fid_vs_size.png      the FID-vs-dataset-size curve
  * results_q1.json             machine-readable results table
"""
import json
import os
import subprocess
import sys

PY = sys.executable
SIZES = [116, 291, 582, 1165]   # ~10%, 25%, 50%, 100% of 1165
EPOCHS = 10
IMG = 64
FID_N = 512


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    os.makedirs("assets", exist_ok=True)
    results = []
    for n in SIZES:
        out = f"runs/size_{n}"
        subset = None if n >= 1165 else n
        train_cmd = [PY, "yi_train.py", "--data", "data", "--out", out,
                     "--epochs", str(EPOCHS), "--image-size", str(IMG),
                     "--batch", "16"]
        if subset is not None:
            train_cmd += ["--subset", str(subset)]
        run(train_cmd)
        run([PY, "fid_eval.py", "--run", out, "--real", "data",
             "--n", str(FID_N), "--image-size", str(IMG)])
        with open(os.path.join(out, "fid.json")) as f:
            fid = json.load(f)["fid"]
        results.append({"dataset_size": n, "fid": fid})
        print(f"== size {n}: FID={fid:.3f}")

    with open("results_q1.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [r["dataset_size"] for r in results]
    ys = [r["fid"] for r in results]
    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys, "o-", color="#c0392b")
    for x, y in zip(xs, ys):
        plt.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8))
    plt.xlabel("Training dataset size (# Yi glyphs)")
    plt.ylabel("FID  (lower = better)")
    plt.title("Q1: Generation quality vs dataset size (64 px, 10 epochs)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("assets/fid_vs_size.png", dpi=120)
    print("Saved assets/fid_vs_size.png and results_q1.json")


if __name__ == "__main__":
    main()
