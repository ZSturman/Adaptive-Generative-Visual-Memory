"""Build the study page: a static folder that runs offline and sends nothing anywhere.

    python study/build.py                          # writes study/dist and study/key.json
    python -m http.server -d study/dist 8000       # then http://localhost:8000/?p=1

Needs only ``pip install -e .``. ``key.json`` says which picture and condition
each trial is. Keep it, together with the ``dist`` folder that was used, and
do not show it to participants or raters.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import degradation as deg  # noqa: E402
import run as bench  # noqa: E402

PEOPLE, SECONDS, SEED = 16, 3, 2026
CONDITIONS = ("remove", "defocus", "progressive", "blurred memory")
# Four per kind, from the held-out photos. Famous places are left out.
PICTURES = {"people": (2, 4, 5, 6), "animals": (2, 4, 9, 11), "buildings": (2, 4, 7, 11),
            "vehicles": (2, 4, 9, 12), "food": (1, 4, 7, 11), "objects": (1, 2, 5, 9)}
PRACTICE = (("coffee.jpg", "remove"), ("cat.jpg", "blurred memory"))


def frames(path: Path) -> dict:
    """Nine pictures per condition, most forgotten first, at equal PSNR across conditions."""
    from agvm import decay_series, encode_image, render_memory
    bench.EVAL_SIDE = 480
    t = bench.load(path)
    h, w = t.shape[:2]
    memory = encode_image(t, detail="high")
    out, want = {}, None
    for c in CONDITIONS:
        if c in deg.TEST:
            style, spread, order, *_ = deg.TEST[c]
            pics = [render_memory(m, (w, h)) for m in
                    decay_series(memory, deg.GRID, style=style, spread=spread, importance=order)]
        else:
            pics = list(deg.blurs(render_memory(memory, (w, h))))
        level = [deg.psnr(t, p) for p in pics]
        want = want or [level[deg.GRID.index(a)] for a in deg.ANCHORS]
        out[c] = [pics[deg.nearest(level, x)] for x in want][::-1]
    return {"photo": t, "psnr": want[::-1], **out}


def main() -> None:
    listing = {p["file"]: p for p in json.loads((deg.PHOTOS / "photos.json").read_text())}
    files = [(kind, f"{kind}-{n:02d}.jpg") for kind, ns in PICTURES.items() for n in ns]
    paths = [deg.PHOTOS / f for _, f in files] + [ROOT / "docs/images/source" / f for f, _ in PRACTICE]
    with ProcessPoolExecutor(deg.WORKERS) as ex:
        made = list(ex.map(frames, paths))
    dist = HERE / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    (dist / "p").mkdir(parents=True)
    build = hashlib.sha256()

    def store(picture) -> str:
        """File names are hashes, so that they give nothing away."""
        raw = picture.tobytes()
        build.update(raw)
        name = f"p/{hashlib.sha256(raw).hexdigest()[:16]}.webp"
        Image.fromarray(np.asarray(picture)).save(dist / name, quality=90, method=6)
        return name

    trials, key = {}, {}
    for (kind, file), m in zip(files + [("practice", f) for f, _ in PRACTICE], made):
        photo = store(m["photo"])
        for c in CONDITIONS:
            if kind == "practice" and (file, c) not in PRACTICE:
                continue
            i = hashlib.sha256(f"{SEED} {file} {c}".encode()).hexdigest()[:10]
            trials[file, c] = {"id": i, "photo": photo, "frames": [store(p) for p in m[c]]}
            key[i] = {"file": file, "kind": kind, "condition": c, "psnr": [round(x, 2) for x in m["psnr"]],
                      "shows": listing[file]["caption"] if file in listing else file[:-4]}

    lists = []
    for person in range(PEOPLE):
        rng = random.Random(SEED + person)
        # Latin square: within each kind a person sees every condition once, and
        # over four people every photo is seen in every condition once.
        mine = [trials[file, CONDITIONS[(k % 4 + k // 4 + person) % 4]] for k, (_, file) in enumerate(files)]
        rng.shuffle(mine)
        lists.append([trials[p] for p in PRACTICE] + mine)
    plan = {"build": build.hexdigest()[:12], "people": PEOPLE, "seconds": SECONDS,
            "practice": len(PRACTICE), "trials": lists}
    (dist / "plan.json").write_text(json.dumps(plan, separators=(",", ":")))
    (HERE / "key.json").write_text(json.dumps({"build": plan["build"], "levels": deg.ANCHORS[::-1],
                                               "trials": key}, indent=1))
    shutil.copy(HERE / "index.html", dist / "index.html")
    size = sum(f.stat().st_size for f in dist.rglob("*") if f.is_file())
    print(f"built {dist} ({size / 1e6:.1f} MB), build {plan['build']}, key in {HERE / 'key.json'}")


if __name__ == "__main__":
    main()
