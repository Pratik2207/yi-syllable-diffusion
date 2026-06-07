"""
Animated 'denoising vs #steps' GIF in the reference's labeled style:
  - top header:  Prompt: "Unconditional Diffusion Model Output"
  - one centered glyph per frame, generated with an increasing number of
    inference steps (1, 2, 3, 5, 10, 20, 50)
  - bottom caption: Steps: N
Same seed every frame, so you watch one glyph sharpen as steps increase.
"""
import argparse, os
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_pil_image
from diffusers import UNet2DModel, DDIMScheduler


def get_font(size):
    for p in (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def center_text(draw, cx, y, text, font, fill="black"):
    b = draw.textbbox((0, 0), text, font=font)
    draw.text((cx - (b[2] - b[0]) / 2, y), text, font=font, fill=fill)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/full_v")
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--cell", type=int, default=256, help="rendered glyph size")
    ap.add_argument("--out", default="assets/diffusion_steps.gif")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet2DModel.from_pretrained(os.path.join(args.run, "unet")).to(device).eval()
    sched = DDIMScheduler.from_pretrained(os.path.join(args.run, "scheduler"))

    @torch.no_grad()
    def generate(steps):
        g = torch.Generator(device=device).manual_seed(args.seed)
        x = torch.randn(1, 1, args.image_size, args.image_size, device=device, generator=g)
        x = x * sched.init_noise_sigma
        sched.set_timesteps(steps)
        for t in sched.timesteps:
            x = sched.step(model(x, t).sample, t, x).prev_sample
        x = (x / 2 + 0.5).clamp(0, 1).cpu()[0]
        return to_pil_image(x).convert("L").resize((args.cell, args.cell), Image.BICUBIC)

    step_list = [1, 2, 3, 5, 10, 20, 50]
    cell, pad, head_h, foot_h = args.cell, 16, 40, 36
    W = cell + 2 * pad
    H = head_h + cell + foot_h
    hfont, sfont = get_font(20), get_font(22)

    frames = []
    for s in step_list:
        glyph = generate(s)
        frame = Image.new("RGB", (W, H), "white")
        frame.paste(glyph.convert("RGB"), (pad, head_h))
        d = ImageDraw.Draw(frame)
        center_text(d, W / 2, 10, 'Prompt: "Unconditional Diffusion Model Output"',
                    get_font(13))
        center_text(d, W / 2, head_h + cell + 6, f"Steps: {s}", sfont)
        frames.append(frame)

    # hold the final (sharpest) frame a bit longer
    durations = [650] * (len(frames) - 1) + [1500]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=False)
    print(f"Saved {args.out}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
