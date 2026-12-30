"""Compare the ways of forgetting, first at equal strength, then at equal error.

    python examples/compare_styles.py [IMAGE]

"Strength" means something different for every style, so the second table is
the fairer one. Everything but "remove" is experimental.
"""

import os
import sys

from PIL import Image

from agvm import decay_series, encode_image, render_memory
from agvm.animation import style_sheet
from agvm.compare import compare_images
from agvm.images import load_image_rgb
from agvm.styles import STYLES

path = sys.argv[1] if len(sys.argv) > 1 else "docs/images/source/coffee.jpg"
os.makedirs("outputs", exist_ok=True)

photo = load_image_rgb(path)
size = photo.shape[1], photo.shape[0]
memory = encode_image(path, detail="medium")
steps = [i / 20 for i in range(21)]

runs = {}
for style in STYLES:
    states = decay_series(memory, steps, style=style)
    runs[style] = [(s, len(m.nodes), compare_images(photo, render_memory(m, size))["psnr"])
                   for s, m in zip(steps, states)]

print("At 50% strength")
for style, run in runs.items():
    print("  {:12} {:3} parts  {:.1f} dB".format(style, *run[10][1:]))

goal = runs["remove"][10][2]
print(f"Closest to {goal:.1f} dB")
for style, run in runs.items():
    s, parts, error = min(run, key=lambda r: abs(r[2] - goal))
    print(f"  {style:12} {parts:3} parts  {error:.1f} dB  at {s:.0%}")

Image.fromarray(style_sheet(memory)).save("outputs/styles.png")
print("side by side -> outputs/styles.png")
