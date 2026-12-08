#!/usr/bin/env python3
"""Colour statistics of image regions, for comparing renders with Mars photographs.
usage: image_stats.py image.png [name:x0,y0,x1,y1 ...]   (fractions of the frame)"""
import sys
from PIL import Image

img = Image.open(sys.argv[1]).convert("RGB")
w, h = img.size
regions = sys.argv[2:] or ["sky:0.1,0.02,0.9,0.15", "ground:0.05,0.72,0.95,0.97", "rocks:0.05,0.55,0.95,0.7"]
for spec in regions:
    name, box = spec.split(":")
    x0, y0, x1, y1 = (float(v) for v in box.split(","))
    px = list(img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))).getdata())
    n = len(px)
    mean = [sum(p[i] for p in px) // n for i in range(3)]
    lum = sorted(0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in px)
    print(f"{name:7s} rgb={mean} p2={int(lum[n // 50])} p50={int(lum[n // 2])} p98={int(lum[n * 49 // 50])}")
