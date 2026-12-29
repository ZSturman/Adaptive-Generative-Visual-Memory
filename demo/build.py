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

from agvm import add_interpretation, encode_image
from agvm.images import load_image_rgb
from agvm.io import dumps
from agvm.styles import STYLES
from states import describe, inside

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"

# Hand-drawn boxes (x0, y0, x1, y1; center 0, y down). AGVM does not find
# objects by itself: these names were added while building the demo.
LABELS = {
    "coffee": {"cup": (-0.45, -0.95, 0.42, 0.15), "handle": (-0.38, 0.2, -0.1, 0.6),
               "spoon": (0.05, 0.15, 0.4, 0.75)},
    "astronaut": {"face": (-0.3, -0.75, 0.1, -0.25), "flag": (-1, -1, -0.72, 0.6),
                  "shuttle": (0.38, -1, 0.85, 0.05), "helmet": (0.08, 0.32, 0.95, 1)},
    "cat": {"left eye": (-0.42, -0.45, -0.05, 0.02), "right eye": (0.28, -0.32, 0.65, 0.1),
            "nose": (0.02, 0.4, 0.36, 0.85)},
}


def example(path: Path) -> dict:
    im = Image.fromarray(load_image_rgb(path))
    im.thumbnail((560, 560), Image.LANCZOS)
    memory = encode_image(np.asarray(im), detail="high")
    for name, box in LABELS.get(path.stem, {}).items():
        ids = inside(memory, box)
        if ids:
            add_interpretation(memory, memory.root_id, name, ids)
    base = f"examples/{path.stem}"
    im.save(DIST / f"{base}.jpg", quality=88)
    (DIST / f"{base}.memory.json").write_text(dumps(memory))
    ways = {}
    for style in STYLES:                    # each is fetched only when a visitor chooses it
        info, frames = describe(memory, np.asarray(im), style=style)
        Image.fromarray(np.concatenate(frames)).save(DIST / f"{base}.{style}.webp", quality=86)
        (DIST / f"{base}.{style}.json").write_text(json.dumps(info, separators=(",", ":")))
        ways[style] = {"sheet": f"{base}.{style}.webp", "info": f"{base}.{style}.json"}
    print(path.stem, len(info["parts"]), "parts,", {x["name"]: len(x["evidence"]) for x in info["labels"]})
    return {"name": path.stem.capitalize(), "source": f"{base}.jpg",
            "memory": f"{base}.memory.json", "ways": ways}


def main() -> None:
    images = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "docs/images/source").glob("*.jpg"))
    shutil.rmtree(DIST, ignore_errors=True)
    (DIST / "examples").mkdir(parents=True)
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(DIST), str(ROOT)],
                   check=True, stdout=subprocess.DEVNULL)
    for name in ("index.html", "worker.js", "states.py"):
        shutil.copy(HERE / name, DIST / name)
    config = {"wheel": next(DIST.glob("*.whl")).name,
              "examples": [example(p) for p in images]}
    (DIST / "config.json").write_text(json.dumps(config, indent=1))
    size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
    print(f"built {DIST} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
