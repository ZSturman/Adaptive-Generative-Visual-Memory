"""Regenerate every generated picture in docs/images from the real encoder.

    python scripts/build_docs_images.py [--baseline DIR]

``--baseline`` is a directory containing the 0.1 ``agvm`` package, needed
only for the before/after sheets (they are left alone without it).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from agvm import decay_series, encode_image, render_memory
from agvm.animation import forgetting_frames, save_animation
from agvm.cli import SAMPLES
from agvm.cli import main as cli
from agvm.fonts import load_font
from agvm.shapefit import DETAIL_LEVELS
from agvm.shapes import SHAPE_KINDS
from agvm.styles import STYLES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
NAMES = ("coffee", "astronaut", "cat")
SOURCES = [OUT / "source" / f"{n}.jpg" for n in NAMES]
OLD = """
import json, sys
import numpy as np
from PIL import Image
from agvm.encoder import encode_image
from agvm.decay import apply_decay
from agvm.render import render_memory
for path, w, h, out in json.loads(sys.argv[1]):
    m = encode_image(path)
    np.save(out, np.stack([render_memory(x, (w, h)) for x in [m] + [apply_decay(m, n) for n in range(1, 7)]]))
"""


def sheet(rows, titles, path, height=170, quality=86):
    """Rows of pictures under column titles, white gutters."""
    gap, head = 6, 26
    rows = [[Image.fromarray(np.asarray(p)).convert("RGB") for p in r] for r in rows]
    width = max(round(p.width * height / p.height) for r in rows for p in r)
    n = len(titles)
    out = Image.new("RGB", (n * width + (n - 1) * gap, head + len(rows) * (height + gap) - gap), "white")
    draw, font = ImageDraw.Draw(out), load_font(15)
    for i, t in enumerate(titles):
        draw.text((i * (width + gap) + 2, 3), t, fill=(30, 30, 30), font=font)
    for j, r in enumerate(rows):
        for i, p in enumerate(r):
            p = p.resize((round(p.width * height / p.height), height), Image.LANCZOS)
            out.paste(p, (i * (width + gap) + (width - p.width) // 2, head + j * (height + gap)))
    out.save(path, quality=quality)
    print(path.relative_to(ROOT), out.size, f"{path.stat().st_size // 1024} KB")


def steps(photo, memory, path, width=520):
    """The idea in four pictures, large enough to read on a phone."""
    pics, titles = [photo], ["1. A photo"]
    for s in (0, 0.3, 0.6):
        m = decay_series(memory, [s])[0]
        n = sum(node.type in SHAPE_KINDS for node in m.nodes.values())
        pics.append(render_memory(m, photo.size))
        what = f"{s:.0%} forgotten: {n} shapes left" if s else f"Redrawn with {n} shapes"
        titles.append(f"{len(pics)}. {what}")
    height, gap, head = round(width * photo.height / photo.width), 14, 40
    out = Image.new("RGB", (2 * width + gap, 2 * (head + height) + gap), "white")
    draw, font = ImageDraw.Draw(out), load_font(24)
    for i, (p, title) in enumerate(zip(pics, titles)):
        x, y = i % 2 * (width + gap), i // 2 * (head + height + gap)
        draw.text((x + 2, y + 5), title, fill=(30, 30, 30), font=font)
        p = Image.fromarray(np.asarray(p)).resize((width, height), Image.LANCZOS)
        out.paste(p, (x, y + head))
    out.save(path, quality=86)
    print(path.relative_to(ROOT), out.size, titles)


def same_error(photo, memory, strength=0.4):
    """Every style, and a plain blur, where its error is closest to hard removal at ``strength``."""
    target = np.asarray(photo, dtype=float)

    def error(p):
        return np.mean((np.asarray(p, dtype=float) - target) ** 2)
    goal = error(render_memory(decay_series(memory, [strength])[0], photo.size))
    out = [photo]
    for style in STYLES:
        pics = [render_memory(m, photo.size)
                for m in decay_series(memory, np.linspace(0, 1, 81), style=style)]
        out.append(min(pics, key=lambda p: abs(error(p) - goal)))
    blurred = [photo.filter(ImageFilter.GaussianBlur(float(r))) for r in np.geomspace(0.5, 80, 80)]
    return out + [min(blurred, key=lambda p: abs(error(p) - goal))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline")
    baseline = p.parse_args().baseline
    originals = [Image.open(s).convert("RGB") for s in SOURCES]
    sizes = [im.size for im in originals]
    high = [encode_image(s, detail="high") for s in SOURCES]
    medium = [encode_image(s) for s in SOURCES]

    save_animation(str(OUT / "forgetting.gif"), forgetting_frames(high[0], 22, (420, 280)), frame_ms=110)
    print("forgetting.gif", (OUT / "forgetting.gif").stat().st_size // 1024, "KB")

    strengths = [0, 0.25, 0.4, 0.55, 0.7, 0.85, 1]
    series = [[render_memory(m, s) for m in decay_series(h, strengths)] for h, s in zip(high, sizes)]
    sheet([[o] + r for o, r in zip(originals, series)],
          ["original"] + [f"{round(s * 100)}% forgotten" if s else "memory" for s in strengths],
          OUT / "forgetting.jpg", 150)

    steps(originals[0], medium[0], OUT / "how-it-works.jpg")

    levels = list(DETAIL_LEVELS)
    sheet([[o] + [render_memory(encode_image(s, detail=d), z) for d in levels]
           for o, s, z in zip(originals, SOURCES, sizes)],
          ["original"] + [f"{d} ({DETAIL_LEVELS[d].shapes})" for d in levels], OUT / "detail.jpg", 180)

    sheet([same_error(o, h) for o, h in zip(originals, high)],
          ["original", *STYLES, "plain blur"], OUT / "styles.jpg", 130)

    models = ["error", "contrast", "structure", "saliency", "combined", "recency", "random"]
    sheet([[render_memory(decay_series(h, [0.6], importance=m)[0], z) for m in models]
           for h, z in zip(high, sizes)], models, OUT / "importance.jpg", 170)

    cli(["gallery", "--cell", "110", "-o", str(OUT / "samples.png")])
    with tempfile.TemporaryDirectory() as tmp:
        memory = os.path.join(tmp, "tree.json")
        cli(["encode", os.path.join(SAMPLES, "07_tree_like_nested_scene.png"), "--mode", "structure",
             "-o", memory])
        cli(["inspect", memory, "-o", str(OUT / "graph.png")])
        if baseline:
            jobs = [(str(s), *z, os.path.join(tmp, f"{i}.npy"))
                    for i, (s, z) in enumerate(zip(SOURCES, sizes))]
            subprocess.run([sys.executable, "-c", OLD, json.dumps(jobs)], check=True, cwd=tmp,
                           env={**os.environ, "PYTHONPATH": str(Path(baseline).resolve())})
            old = [np.load(j[3]) for j in jobs]
            sheet([[o, a[0], render_memory(m, z), render_memory(h, z)]
                   for o, a, m, h, z in zip(originals, old, medium, high, sizes)],
                  ["original", "0.1.0", "0.2.0 medium", "0.2.0 high"], OUT / "before-after.jpg", 230)
            new = [[render_memory(x, sizes[0]) for x in decay_series(high[0], [i / 6 for i in range(7)])]]
            sheet([list(old[0])] + new, ["encoded"] + [f"level {i}" for i in range(1, 7)],
                  OUT / "before-after-decay.jpg", 150)


if __name__ == "__main__":
    main()
