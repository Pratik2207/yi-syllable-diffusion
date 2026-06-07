"""Make a preview grid of real (ground-truth) Yi glyph renders for docs."""
import argparse, os, random
from PIL import Image


def make_grid(images, rows, cols):
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(images):
        grid.paste(im, ((i % cols) * w, (i // cols) * h))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--out", default="assets/real_samples.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    paths = sorted(p for p in os.listdir(args.data) if p.endswith(".png"))
    random.seed(args.seed)
    pick = random.sample(paths, args.rows * args.cols)
    imgs = [Image.open(os.path.join(args.data, p)).convert("RGB") for p in pick]
    make_grid(imgs, args.rows, args.cols).save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
