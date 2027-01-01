"""Made pictures for the iPhone and iPad test, and a check of the files the device saved.

    python demo/iphone/fixtures.py                # writes fixtures/, which the test app takes along
    python demo/iphone/fixtures.py FILE ...       # opens files saved on the device with agvm

Needs a Mac (`sips` writes HEIC).
"""

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from agvm.cli import main as agvm

SOURCE = Path(__file__).resolve().parents[2] / "docs/images/source/cat.jpg"
TAKEN = {0x0132: "2040:01:01 12:00:00"}  # a date that no real photo on the device has


def scene(width, height):
    """The cat photo with noise, a red band on top and a blue one below, so a wrong turn shows."""
    small = Image.open(SOURCE).convert("RGB").resize((width, height))
    noise = np.random.default_rng(1).integers(-6, 7, (height, width, 1))
    a = np.clip(np.asarray(small).astype(int) + noise, 0, 255).astype("uint8")
    a[: height // 6], a[-height // 6 :] = (220, 20, 20), (20, 20, 220)
    return Image.fromarray(a)


def phone_jpeg(path, width, height):
    """Stored sideways with a note to turn it, as phones do."""
    exif = Image.Exif()
    exif[0x0112], exif[0x0132] = 6, TAKEN[0x0132]
    exif.get_ifd(0x8769)[0x9003] = TAKEN[0x0132]
    scene(width, height).transpose(Image.Transpose.ROTATE_90).save(path, quality=92, exif=exif)


def make(folder):
    phone_jpeg(folder / "agvm-a.jpg", 3024, 4032)
    phone_jpeg(folder / "big.jpg", 6048, 8064)
    for source, name in (("agvm-a.jpg", "agvm-f.heic"), ("big.jpg", "agvm-c.heic")):
        subprocess.run(
            ["sips", "-s", "format", "heic", folder / source, "--out", folder / name],
            check=True,
            capture_output=True,
        )
    (folder / "big.jpg").unlink()
    scene(900, 1200).save(folder / "agvm-e.png")


def check(path):
    data = path.read_bytes()
    if data[:4] == b"\x89PNG":
        image = Image.open(io.BytesIO(data))
        image.load()
        return f"picture, {image.width} x {image.height}"
    memory = json.loads(data)
    with tempfile.TemporaryDirectory() as tmp:
        file, again = Path(tmp) / "back.json", Path(tmp) / "back.png"
        file.write_bytes(data)
        if agvm(["render", str(file), "-o", str(again)]):
            raise SystemExit("agvm could not draw it")
        drawn = Image.open(again)
        drawn.load()
    nodes = len(memory["nodes"])
    return f"memory, schema {memory['schema_version']}, {nodes} parts, {drawn.width} x {drawn.height}"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            print(Path(name).name, check(Path(name)))
    else:
        folder = Path(__file__).parent / "fixtures"
        folder.mkdir(exist_ok=True)
        make(folder)
        for p in sorted(folder.iterdir()):
            print(p.name, f"{p.stat().st_size / 1e6:.1f} MB")
