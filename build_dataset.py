"""
Build the Yi syllable image dataset by rendering glyphs from NotoSansYi-Regular.ttf.

Adapted from the Chinese-character reference notebook's "Step 2" image-creation logic,
but driven by Yi-names.txt (Unicode Yi Syllables block, U+A000..U+A48C) instead of
the Unihan kDefinition file.

Usage:
    python build_dataset.py --image-size 128 --out data
"""
import argparse
import json
import os
import re
from PIL import Image, ImageDraw, ImageFont


def parse_yi_names(path):
    """Parse lines like:  'U+A000 ꀀ\tkYiSyllableName\tYI SYLLABLE IT'.

    Returns list of (codepoint_int, hexcode_str, caption_str).
    """
    rows = []
    pat = re.compile(r"U\+([0-9A-Fa-f]+)\s+\S+\s+kYiSyllableName\s+(.+?)\s*$")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if m:
                cp = int(m.group(1), 16)
                rows.append((cp, m.group(1).upper(), m.group(2).strip()))
    return rows


def create_image(character, font, image_size=(128, 128), y_offset=-16):
    """Render a single glyph centered on a white canvas (matches reference logic)."""
    image = Image.new("RGB", image_size, "white")
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), character, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (image_size[0] - text_w) / 2 - bbox[0]
    y = (image_size[1] - text_h) / 2 - bbox[1] + y_offset
    draw.text((x, y), character, fill="black", font=font)
    return image


def is_supported(character, font, image_size=(128, 128)):
    """A glyph is unsupported if it renders identically to U+FFFD (replacement char)."""
    img_char = create_image(character, font, image_size)
    img_unknown = create_image("�", font, image_size)
    # Also reject blank (all-white) renders.
    if img_char.tobytes() == img_unknown.tobytes():
        return False
    if img_char.getbbox() is None:  # completely blank
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="Yi-names.txt")
    ap.add_argument("--font", default="NotoSansYi-Regular.ttf")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--font-size", type=int, default=100)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    font = ImageFont.truetype(args.font, args.font_size)
    rows = parse_yi_names(args.names)
    print(f"Parsed {len(rows)} Yi syllable entries from {args.names}")

    size = (args.image_size, args.image_size)
    meta = []
    saved, skipped = 0, 0
    for cp, hexcode, caption in rows:
        ch = chr(cp)
        if not is_supported(ch, font, size):
            skipped += 1
            continue
        img = create_image(ch, font, size)
        fname = f"{hexcode}.png"
        img.save(os.path.join(args.out, fname))
        meta.append({"file_name": fname, "unicode": hexcode, "caption": caption})
        saved += 1

    with open(os.path.join(args.out, "metadata.jsonl"), "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"Saved {saved} images to '{args.out}/' (skipped {skipped} unsupported).")
    print(f"Wrote metadata.jsonl with {len(meta)} records.")


if __name__ == "__main__":
    main()
