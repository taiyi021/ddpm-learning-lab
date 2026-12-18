#!/usr/bin/env python3
"""Make a labelled side-by-side comparison sheet from two sample grids."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    for p in [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left-image", required=True)
    ap.add_argument("--left-label", required=True)
    ap.add_argument("--right-image", required=True)
    ap.add_argument("--right-label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    cell = 520
    gap = 24
    top = 78 if args.title else 46
    label_h = 38
    W = cell * 2 + gap * 3
    H = top + label_h + cell + 28
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(28)
    f_label = load_font(21)
    ink = (30, 41, 39)
    teal = (47, 111, 101)
    amber = (138, 90, 28)

    if args.title:
        draw.text((gap, 18), args.title, font=f_title, fill=ink)

    for img_path, label, x, color in [
        (args.left_image, args.left_label, gap, teal),
        (args.right_image, args.right_label, gap * 2 + cell, amber),
    ]:
        f = f_label
        for sz in range(21, 13, -1):
            cand = load_font(sz)
            if draw.textlength(label, font=cand) <= cell:
                f = cand
                break
        draw.text((x, top), label, font=f, fill=color)
        im = Image.open(img_path).convert("L").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im.convert("RGB"), (x, top + label_h))
        draw.rectangle([x, top + label_h, x + cell, top + label_h + cell], outline=(210, 222, 218), width=2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG", dpi=(240, 240))
    print(f"wrote {out} ({W}x{H})")


if __name__ == "__main__":
    main()
