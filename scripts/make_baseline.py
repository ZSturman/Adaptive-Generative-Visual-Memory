"""Freeze what a released version does, so later versions can be checked against it.

    python scripts/make_baseline.py       # run with the release installed, not with newer code

``tests/baseline`` was written by 0.2.0a1 (commit 620e872). ``tests/test_baseline.py``
decays the stored memory again and compares. Do not regenerate it for a code change:
the point is to notice when default behavior moves.
"""

import json
from pathlib import Path

from PIL import Image

import agvm
from agvm import decay_series, encode_image
from agvm.io import save_memory

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "baseline"
STRENGTHS = [0.2, 0.5, 0.8]

if __name__ == "__main__":
    assert agvm.__version__ == "0.2.0a1", "the baseline belongs to 0.2.0a1"
    im = Image.open(ROOT / "docs/images/source/coffee.jpg").convert("RGB")
    im.thumbnail((240, 240), Image.LANCZOS)
    memory = encode_image(im, detail="medium")
    save_memory(memory, OUT / "coffee.json.gz")
    out = {}
    for importance in ("error", "structure"):
        for s, m in zip(STRENGTHS, decay_series(memory, STRENGTHS, importance=importance)):
            save_memory(m, OUT / f"coffee.{importance}.{s:g}.json.gz")
            out[f"{importance} {s:g}"] = len(m.nodes)
    print(json.dumps(out))
