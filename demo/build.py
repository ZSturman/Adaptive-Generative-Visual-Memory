"""Assemble the static browser demo into ``demo/dist``.

    python demo/build.py [IMAGE ...]       # default: examples in docs/images/source
    python -m http.server -d demo/dist     # then open http://localhost:8000

The page runs the agvm wheel in the browser through Pyodide. Examples are
encoded ahead of time so they appear instantly. Nothing here deploys.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from agvm import decay_series, encode_image, render_memory
from agvm.compare import psnr
from agvm.decay import DEFAULT_IMPORTANCE
from agvm.images import load_image_rgb
from agvm.io import dumps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"
STEPS = 25


def example(path: Path) -> dict:
    im = Image.fromarray(load_image_rgb(path))
    im.thumbnail((560, 560), Image.LANCZOS)
    rgb = np.asarray(im)
    h, w = rgb.shape[:2]
    memory = encode_image(rgb, detail="high")
    states, frames, last = [], [], None
    for m in decay_series(memory, [i / (STEPS - 1) for i in range(STEPS)]):
        key = (m.metrics["decay_mse"], m.metrics["complexity_total"])
        if key != last:
            frames.append(render_memory(m, (w, h)))
            last = key
        states.append({"strength": m.metrics["decay_strength"], "frame": len(frames) - 1,
                       "parts": len(m.nodes), "complexity": m.total_complexity(),
                       "psnr": round(psnr(rgb, frames[-1]), 1)})
    base = f"examples/{path.stem}"
    im.save(DIST / f"{base}.jpg", quality=88)
    Image.fromarray(np.concatenate(frames)).save(DIST / f"{base}.frames.webp", quality=88)
    (DIST / f"{base}.memory.json").write_text(dumps(memory))
    (DIST / f"{base}.info.json").write_text(json.dumps(
        {"w": w, "h": h, "frames": len(frames), "states": states}))
    return {"name": path.stem.capitalize(), "source": f"{base}.jpg", "sheet": f"{base}.frames.webp",
            "memory": f"{base}.memory.json", "info": f"{base}.info.json"}


def main() -> None:
    images = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "docs/images/source").glob("*.jpg"))
    shutil.rmtree(DIST, ignore_errors=True)
    (DIST / "examples").mkdir(parents=True)
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(DIST), str(ROOT)],
                   check=True, stdout=subprocess.DEVNULL)
    for name in ("index.html", "worker.js"):
        shutil.copy(HERE / name, DIST / name)
    config = {"wheel": next(DIST.glob("*.whl")).name, "importance": DEFAULT_IMPORTANCE,
              "examples": [example(p) for p in images]}
    (DIST / "config.json").write_text(json.dumps(config, indent=1))
    size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
    print(f"built {DIST} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
