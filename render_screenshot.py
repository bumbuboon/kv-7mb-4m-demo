#!/usr/bin/env python3
"""Render results/run_log.txt into a crisp dark-terminal PNG screenshot."""

import argparse
import os
from PIL import Image, ImageDraw, ImageFont


def load_mono_font(size: int):
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render(log_path: str, out_path: str):
    with open(log_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]

    font = load_mono_font(22)
    pad_x, pad_y = 32, 28
    line_gap = 10

    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)
    bboxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    max_w = max(b[2] - b[0] for b in bboxes)
    line_h = max(b[3] - b[1] for b in bboxes)

    width = max_w + pad_x * 2
    height = len(lines) * (line_h + line_gap) - line_gap + pad_y * 2

    bg = (13, 17, 23)        # GitHub dark terminal
    fg_default = (230, 237, 243)
    fg_muted = (139, 148, 158)
    fg_cyan = (121, 192, 255)
    fg_green = (86, 211, 100)
    fg_red = (255, 123, 114)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    y = pad_y
    for line in lines:
        if line.startswith("====") or line.startswith("----"):
            draw.text((pad_x, y), line, font=font, fill=fg_muted)
        elif line.startswith("DEMO:"):
            draw.text((pad_x, y), line, font=font, fill=fg_cyan)
        elif line.startswith("Method:") or line.startswith("Note:"):
            draw.text((pad_x, y), line, font=font, fill=fg_muted)
        elif "100.0%" in line and "0.0%" in line:
            # Highlight 100.0% in green and 0.0% in red while keeping exact monospace alignment
            idx_near = line.rfind("100.0%")
            idx_far = line.rfind("0.0%")
            prefix = line[:idx_near]
            mid = line[idx_near + 6 : idx_far]
            suffix = line[idx_far + 4 :]

            x = pad_x
            draw.text((x, y), prefix, font=font, fill=fg_default)
            x += draw.textlength(prefix, font=font)
            draw.text((x, y), "100.0%", font=font, fill=fg_green)
            x += draw.textlength("100.0%", font=font)
            draw.text((x, y), mid, font=font, fill=fg_default)
            x += draw.textlength(mid, font=font)
            draw.text((x, y), "0.0%", font=font, fill=fg_red)
            x += draw.textlength("0.0%", font=font)
            draw.text((x, y), suffix, font=font, fill=fg_default)
        else:
            draw.text((pad_x, y), line, font=font, fill=fg_default)
        y += line_h + line_gap

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    img.save(out_path)
    print(f"Saved screenshot to {out_path} ({width}x{height})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="results/run_log.txt")
    parser.add_argument("--out", default="assets/benchmark_4m_screenshot.png")
    args = parser.parse_args()
    render(args.log, args.out)
