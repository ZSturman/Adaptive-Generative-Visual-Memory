"""Quantitative benchmarks for AGVM.

    python benchmarks/run.py fetch                 # download the public corpus
    python benchmarks/run.py all                   # run everything
    python benchmarks/run.py importance --limit 6  # one section, fewer images

Sections: ``detail`` (quality/size per detail level), ``tools`` (other
programs and codecs), ``decay`` (quality along the forgetting curve),
``importance`` (which importance model forgets best), ``timing``.

Perceptual scores need ``pip install torch lpips open_clip_torch`` and are
skipped without them. ``--primitive PATH`` adds fogleman/primitive;
BlurHash is included when ``blurhash`` is importable. Results are written to
``benchmarks/results/<section>.json``; ``report`` turns them into Markdown.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CORPUS = Path(os.environ.get("AGVM_CORPUS", HERE / ".corpus"))
RESULTS = HERE / "results"
SKI = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/"
URLS = {f"kodim{i:02d}.png": f"https://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png"
        for i in range(1, 25)}
URLS.update({n: SKI + n for n in ("astronaut.png", "coffee.png", "chelsea.png", "rocket.jpg")})

STRENGTHS = [round(i / 12, 4) for i in range(13)]
EVAL_SIDE = 384          # all quality metrics are computed at this long side


def fetch() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (CORPUS / name).exists():
            print("fetching", name)
            urllib.request.urlretrieve(url, CORPUS / name)


def corpus(limit=None):
    files = [CORPUS / n for n in URLS if (CORPUS / n).exists()]
    if not files:
        sys.exit("no images found; run `python benchmarks/run.py fetch` first")
    if limit and limit < len(files):
        files = [files[int(i)] for i in np.linspace(0, len(files) - 1, limit)]
    return files


def load(path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    s = EVAL_SIDE / max(img.size)
    return np.asarray(img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS))


# -- metrics -----------------------------------------------------------------

class Perceptual:
    """LPIPS distance and CLIP agreement; inert when torch is missing."""

    def __init__(self):
        self.ok = False
        try:
            import lpips
            import open_clip
            import torch
        except ImportError:
            return
        self.torch = torch
        try:
            self.lpips = lpips.LPIPS(net="alex", verbose=False).eval()
        except Exception as exc:   # e.g. weights this torch version refuses to unpickle
            print(f"perceptual scores skipped: {str(exc).splitlines()[0]}", file=sys.stderr)
            return
        self.clip, _, self.prep = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.clip.eval()
        self.ok = True

    def embed(self, imgs):
        with self.torch.no_grad():
            out = []
            for i in range(0, len(imgs), 32):
                x = self.torch.stack([self.prep(Image.fromarray(a)) for a in imgs[i:i + 32]])
                e = self.clip.encode_image(x)
                out.append((e / e.norm(dim=-1, keepdim=True)).numpy())
        return np.concatenate(out)

    def distance(self, a, b):
        t = [self.torch.from_numpy(x.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
             for x in (a, b)]
        with self.torch.no_grad():
            return float(self.lpips(*t))


def score(rows, targets, perceptual):
    """Add metrics to rows holding ``image`` and ``pixels``; drops pixels."""
    from agvm.compare import mse, ssim
    names = sorted(targets)
    bank = perceptual.embed([targets[n] for n in names]) if perceptual.ok else None
    emb = perceptual.embed([r["pixels"] for r in rows]) if perceptual.ok else None
    for k, r in enumerate(rows):
        a, b = targets[r["image"]], r.pop("pixels")
        r["psnr"] = float(-10 * np.log10(max(mse(a, b), 1e-10)))
        r["ssim"] = ssim(a, b)
        if perceptual.ok:
            sims = bank @ emb[k]
            r["lpips"] = perceptual.distance(a, b)
            r["clip"] = float(sims[names.index(r["image"])])
            r["match"] = float(names[int(sims.argmax())] == r["image"])
    return rows


# -- workers -------------------------------------------------------------------

def sizes(memory):
    from agvm.io import dumps
    text = dumps(memory, pretty=False)
    # Provenance (history, metrics) is not part of the picture.
    d = json.loads(text)
    d.pop("history", None), d.pop("metrics", None)
    core = json.dumps(d, separators=(",", ":")).encode()
    return {"json": len(text), "gz": len(gzip.compress(core, mtime=0))}


def describe(memory, target):
    from agvm.render import render_memory
    h, w = target.shape[:2]
    return {"pixels": render_memory(memory, (w, h)), "complexity": memory.total_complexity(),
            "nodes": len(memory.nodes), **sizes(memory)}


def w_detail(job):
    from agvm import encode_image
    path, name, kwargs = job
    t = load(path)
    return {"image": path.name, "variant": name, **describe(encode_image(t, **kwargs), t)}


def w_decay(job):
    from agvm import encode_image
    from agvm.decay import decay_series
    path, importance, kwargs = job
    t = load(path)
    m = encode_image(t, **kwargs)
    if importance == "backward":
        series = backward_series(m)
    else:
        series = decay_series(m, STRENGTHS, importance=importance)
    return [{"image": path.name, "variant": importance, "strength": s, **describe(d, t)}
            for s, d in zip(STRENGTHS, series)]


def backward_series(memory):
    """Ablation: repeatedly delete whichever layer is least missed right now."""
    from agvm import decay

    class Backward(decay._Forgetter):
        def _rank(self):
            left, order = list(range(len(self.layers))), []
            while left:
                best = None
                for i in left:
                    keep = [j for j in left if j != i]
                    pic = self._paint(self.bases[-1].rgb, self.W[keep], self.C[keep])
                    c = self.model.cost(pic - self.ref)
                    if best is None or c < best[0]:
                        best = (c, i)
                left.remove(best[1])
                order.append(best[1])
            states = [(v, frozenset()) for v in range(len(self.bases))]
            present = []
            for i in reversed(order):
                present.append(i)
                states.append((len(self.bases) - 1, frozenset(present)))
            return states

    original = decay._Forgetter
    decay._Forgetter = Backward
    try:
        return decay.decay_series(memory, STRENGTHS, importance="error")
    finally:
        decay._Forgetter = original


def codec(target, limit, fmt):
    """Best image a codec reaches within ``limit`` bytes, scaling as needed."""
    from agvm.compare import mse
    im, best = Image.fromarray(target), None
    for side in (12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384):
        s = side / max(im.size)
        small = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        for q in (1, 5, 10, 20, 35, 50, 70, 90):
            b = io.BytesIO()
            small.save(b, fmt, quality=q, **({"method": 6} if fmt == "WEBP" else {"optimize": True}))
            if b.tell() > limit:
                break
            out = np.asarray(Image.open(b).convert("RGB").resize(im.size, Image.BICUBIC))
            e = mse(target, out)
            if best is None or e < best[0]:
                best = (e, out, b.tell())
    return best and {"pixels": best[1], "gz": best[2]}


def w_tools(job):
    path, primitive, baseline = job
    from agvm import encode_image
    t = load(path)
    h, w = t.shape[:2]
    rows = []

    def add(name, d):
        if d:
            rows.append({"image": path.name, "variant": name, **d})

    m = encode_image(t, detail="medium")
    ours = describe(m, t)
    n = sum(node.type != "composition" for node in m.nodes.values()) - 1
    add("AGVM 0.2 medium", {**ours, "shapes": n})
    small = Image.fromarray(t).resize((8, 8), Image.BOX)
    add("8x8 thumbnail", {"pixels": np.asarray(small.resize((w, h), Image.BICUBIC)), "gz": 192})
    add("WebP, same bytes", codec(t, ours["gz"], "WEBP"))
    add("JPEG, same bytes", codec(t, ours["gz"], "JPEG"))
    try:
        import blurhash
        small32 = Image.fromarray(t).resize((32, max(1, round(32 * h / w))), Image.BOX)
        code = blurhash.encode(np.asarray(small32).tolist(), 4, 3)
        img = np.asarray(blurhash.decode(code, w, h), dtype=np.uint8)
        add("BlurHash 4x3", {"pixels": img, "gz": len(code)})
    except Exception as exc:                                   # optional tool
        print("blurhash skipped:", exc, file=sys.stderr)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.png")
        Image.fromarray(t).save(src)
        if primitive:
            for mode, label in ((0, "any shape"), (1, "triangles")):
                png, svg = os.path.join(tmp, "o.png"), os.path.join(tmp, "o.svg")
                t0 = time.time()
                subprocess.run([primitive, "-i", src, "-o", png, "-o", svg, "-n", str(n), "-m",
                                str(mode), "-r", "256", "-s", str(max(w, h))],
                               check=True, capture_output=True)
                out = Image.open(png).convert("RGB").resize((w, h), Image.LANCZOS)
                add(f"primitive ({label})", {
                    "pixels": np.asarray(out), "seconds": time.time() - t0, "shapes": n,
                    "gz": len(gzip.compress(Path(svg).read_bytes()))})
        if baseline:
            js, png = os.path.join(tmp, "m.json"), os.path.join(tmp, "m.png")
            env = {**os.environ, "PYTHONPATH": baseline}
            for args in (["encode", src, "-o", js], ["render", js, "-o", png, "--size", f"{w}x{h}"]):
                subprocess.run([sys.executable, "-m", "agvm", *args], check=True, env=env,
                               cwd=tmp, capture_output=True)
            d = json.loads(Path(js).read_text())
            d.pop("history"), d.pop("metrics")
            core = json.dumps(d, separators=(",", ":")).encode()
            add("AGVM 0.1", {"pixels": np.asarray(Image.open(png)), "nodes": len(d["nodes"]),
                             "gz": len(gzip.compress(core))})
    return rows


# -- sections --------------------------------------------------------------------

def pool(fn, jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs))


def save(section, rows, **meta):
    RESULTS.mkdir(exist_ok=True)
    rows = [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    out = {"section": section, "images": len({r["image"] for r in rows}), **meta, "rows": rows}
    text = json.dumps(out, indent=None, separators=(",", ":"),
                      default=float).replace("},{", "},\n{")
    (RESULTS / f"{section}.json").write_text(text + "\n")


def table(rows, keys, by="variant"):
    order = list(dict.fromkeys(r[by] for r in rows))
    lines = ["| " + " | ".join([by] + keys) + " |", "|" + "---|" * (len(keys) + 1)]
    fmt = {"psnr": "{:.2f}", "ssim": "{:.3f}", "lpips": "{:.3f}", "clip": "{:.3f}",
           "match": "{:.0%}", "seconds": "{:.2f}"}
    for v in order:
        cells = []
        for k in keys:
            vals = [r[k] for r in rows if r[by] == v and k in r]
            cells.append(fmt.get(k, "{:.0f}").format(np.mean(vals)) if vals else "–")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("section", choices=["fetch", "detail", "tools", "decay", "importance",
                                       "timing", "report", "all"])
    p.add_argument("--limit", type=int, help="use only this many images")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    p.add_argument("--primitive", help="path to the fogleman/primitive binary")
    p.add_argument("--baseline", help="directory containing the agvm 0.1 package")
    a = p.parse_args()
    if a.section == "fetch":
        return fetch()
    todo = ["detail", "tools", "decay", "importance", "timing"] if a.section == "all" \
        else [a.section]
    if a.section != "report":
        files = corpus(a.limit)
        targets = {f.name: load(f) for f in files}
        per = Perceptual() if todo != ["timing"] else None
    if "detail" in todo:
        variants = {"structure only": dict(mode="structure"),
                    **{d: dict(detail=d) for d in ("sketch", "low", "medium", "high", "ultra")},
                    "medium, no structure stage": dict(mode="shapes"),
                    "medium, ellipses only": dict(kinds=("ellipse",)),
                    "medium, triangles only": dict(kinds=("triangle",)),
                    "medium, focus 0.5": dict(focus=0.5)}
        jobs = [(f, n, k) for f in files for n, k in variants.items()]
        save("detail", score(pool(w_detail, jobs, a.workers), targets, per))
    if "tools" in todo:
        jobs = [(f, a.primitive, a.baseline) for f in files]
        save("tools", score([r for rs in pool(w_tools, jobs, a.workers) for r in rs], targets, per))
    if "decay" in todo:
        from agvm.decay import DEFAULT_IMPORTANCE
        jobs = [(f, DEFAULT_IMPORTANCE, {}) for f in files]
        save("decay", score([r for rs in pool(w_decay, jobs, a.workers) for r in rs], targets, per))
    if "importance" in todo:
        from agvm.importance import BASELINES, IMPORTANCE_MODELS
        jobs = [(f, i, {}) for f in files
                for i in IMPORTANCE_MODELS + BASELINES + ("backward",)]
        save("importance", score([r for rs in pool(w_decay, jobs, a.workers) for r in rs],
                                 targets, per))
    if "timing" in todo:
        from agvm import encode_image, render_memory
        from agvm.decay import decay_series
        rows = []
        for f in files[:: max(1, len(files) // 6)][:6]:
            full = np.asarray(Image.open(f).convert("RGB"))
            for d in ("structure only", "sketch", "low", "medium", "high", "ultra"):
                kw = dict(mode="structure") if d == "structure only" else dict(detail=d)
                t0 = time.perf_counter()
                m = encode_image(full, **kw)
                t1 = time.perf_counter()
                render_memory(m, (512, 512))
                t2 = time.perf_counter()
                decay_series(m, STRENGTHS)
                t3 = time.perf_counter()
                rows.append({"image": f.name, "variant": d, "encode_ms": 1e3 * (t1 - t0),
                             "render512_ms": 1e3 * (t2 - t1), "decay13_ms": 1e3 * (t3 - t2)})
        save("timing", rows, machine=f"{platform.system()} {platform.machine()}, "
             f"Python {platform.python_version()}, NumPy {np.__version__}")
    show(todo if a.section != "report" else [p.stem for p in RESULTS.glob("*.json")])


def show(sections) -> None:
    keys = {"detail": ["nodes", "gz", "psnr", "ssim", "lpips", "clip", "match"],
            "tools": ["shapes", "gz", "psnr", "ssim", "lpips", "clip", "match", "seconds"],
            "decay": ["complexity", "nodes", "gz", "psnr", "ssim", "lpips", "clip", "match"],
            "importance": ["psnr", "ssim", "lpips", "clip", "match"],
            "timing": ["encode_ms", "render512_ms", "decay13_ms"]}
    for s in sections:
        d = json.loads((RESULTS / f"{s}.json").read_text())
        rows = d["rows"]
        if s == "importance":            # average over the interior of the curve
            rows = [r for r in rows if 0 < r["strength"] < 1]
        print(f"\n### {s} ({d['images']} images{', ' + d['machine'] if 'machine' in d else ''})\n")
        print(table(rows, keys[s], by="strength" if s == "decay" else "variant"))


if __name__ == "__main__":
    main()
