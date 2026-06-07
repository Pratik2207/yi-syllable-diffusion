"""Stack each size-model's 4x4 sample grid with a label, for the Q1 visual."""
import os
from PIL import Image, ImageDraw, ImageFont

SIZES = [116, 291, 582, 1165]
cells = []
label_w = 150
for n in SIZES:
    img = Image.open(f"runs/size_{n}/samples.png").convert("RGB")
    row = Image.new("RGB", (label_w + img.width, img.height), "white")
    d = ImageDraw.Draw(row)
    d.text((10, img.height // 2 - 10), f"{n} glyphs", fill="black",
           font=ImageFont.load_default())
    row.paste(img, (label_w, 0))
    cells.append(row)

W = max(c.width for c in cells)
H = sum(c.height for c in cells) + 10 * (len(cells) - 1)
canvas = Image.new("RGB", (W, H), "white")
y = 0
for c in cells:
    canvas.paste(c, (0, y))
    y += c.height + 10
os.makedirs("assets", exist_ok=True)
canvas.save("assets/samples_by_size.png")
print("Saved assets/samples_by_size.png")
