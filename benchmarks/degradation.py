"""Compare ways of forgetting at equal error and at equal file size.

    python benchmarks/degradation.py tune       # 28 development photos: choose settings
    python benchmarks/degradation.py tune2      # same photos: how much blur `defocus` needs
    python benchmarks/degradation.py test       # held-out CC0 photos: the comparison itself
    python benchmarks/degradation.py percent    # test photos at equal strength; added after the test
    python benchmarks/degradation.py report [tune|tune2|test|percent]
    python benchmarks/degradation.py disagree   # why the measures contradict each other
    python benchmarks/degradation.py chart
    python benchmarks/degradation.py timing

"Strength" means something different for every method, so the test does not
compare methods at equal strength (``percent`` does, as description). For each
photo, hard removal at strengths 10% to 90% sets nine reference levels, and
every other method is run at 81 settings and picked where it is closest to that
level:

* **equal error**: same PSNR against the original photo;
* **equal size**: same number of gzipped bytes of the stored picture.

``docs/DEGRADATION.md`` holds the hypotheses, which were committed before
``test`` was first run, and the results.
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as bench  # noqa: E402
import semantics  # noqa: E402

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "photos"
ANCHORS = [round(0.1 * i, 1) for i in range(1, 10)]
GRID = [round(i / 80, 4) for i in range(81)]
WORKERS = max(1, (os.cpu_count() or 2) * 2 // 3)
# A second, differently trained model, so that no finding rests on one viewer.
VIEWERS = (("ViT-B-32", "laion2b_s34b_b79k"), ("ViT-B-16-SigLIP", "webli"))

# name -> (style, spread, importance[, defocus constant]). Settings of the held-out test, frozen after `tune`.
TEST = {
    "remove": ("remove", 1.0, "error"),
    "soften": ("soften", 1.0, "error"),
    "soften, spread 4": ("soften", 4.0, "error"),
    "fade": ("fade", 1.0, "error"),
    "desaturate": ("desaturate", 1.0, "error"),
    "simplify": ("simplify", 1.0, "error"),
    "progressive": ("progressive", 1.0, "error"),
    "defocus": ("defocus", 1.0, "error", 0.25),
    "remove, random order": ("remove", 1.0, "random"),
    "defocus, random order": ("defocus", 1.0, "random", 0.25),
}
TUNE = {"remove": ("remove", 1.0, "error"),
        **{f"{s} x{w:g}": (s, w, "error") for w in (0.5, 1.0, 2.0, 4.0)
           for s in ("soften", "fade", "desaturate", "simplify", "soften+fade", "progressive")}}
TUNE2 = {"remove": ("remove", 1.0, "error"),
         **{f"defocus {k:g}": ("defocus", 1.0, "error", k) for k in (0.06, 0.12, 0.25, 0.5, 1.0)}}


def photos(split: str):
    """``[(path, group, description)]`` for a split."""
    if split.startswith("tune"):
        return [(f, *semantics.PHOTOS[f.name]) for f in bench.corpus() if f.name in semantics.PHOTOS]
    listing = json.loads((PHOTOS / "photos.json").read_text())
    return [(PHOTOS / p["file"], p["group"], p["caption"]) for p in listing]


def psnr(a, b) -> float:
    err = np.mean((a / 255.0 - b / 255.0) ** 2)
    return float(-10 * np.log10(max(err, 1e-10)))


def core_bytes(memory) -> int:
    return bench.sizes(memory)["gz"]


def blurs(picture):
    """Gaussian blurs from none to almost flat."""
    im, side = Image.fromarray(picture), max(picture.shape)
    for r in np.concatenate([[0], np.geomspace(0.3, side, 80)]):
        yield np.asarray(im.filter(ImageFilter.GaussianBlur(float(r))))


def thumbnails(picture):
    """Box-averaged to a small grid and enlarged again smoothly."""
    im, side = Image.fromarray(picture), max(picture.shape)
    for n in sorted({int(round(v)) for v in np.geomspace(1, side, 81)}, reverse=True):
        small = im.resize((max(1, round(im.width * n / side)), max(1, round(im.height * n / side))),
                          Image.BOX)
        yield np.asarray(small.resize(im.size, Image.BICUBIC))


def nearest(levels, wanted) -> int:
    return int(np.argmin(np.abs(np.asarray(levels, dtype=float) - wanted)))


def worker(job):
    from agvm import decay_series, encode_image, render_memory, styles
    path, methods, detail, baselines = job
    t = bench.load(path)
    h, w = t.shape[:2]
    memory = encode_image(t, detail=detail)
    full = render_memory(memory, (w, h))
    rows = []

    def add(name, criterion, anchor, pixels, **extra):
        rows.append({"image": path.name, "method": name, "criterion": criterion, "anchor": anchor,
                     "pixels": pixels, **extra})

    add("photo", "none", 0.0, t)
    add("memory", "none", 0.0, full, bytes=core_bytes(memory), parts=len(memory.nodes))
    want = None
    for name, (style, spread, order, *blur) in methods.items():
        styles.DEFOCUS = blur[0] if blur else styles.DEFOCUS
        series = decay_series(memory, GRID, style=style, spread=spread, importance=order)
        pics, last, key = [], None, None
        for m in series:                        # neighbors are often the same state
            k = json.dumps(m.to_dict()["nodes"], sort_keys=True)
            pics.append(last if k == key else render_memory(m, (w, h)))
            last, key = pics[-1], k
        error, size = [psnr(t, p) for p in pics], [core_bytes(m) for m in series]
        if want is None:                        # the first method sets the levels
            at = [GRID.index(a) for a in ANCHORS]
            want = {"error": [error[i] for i in at], "size": [size[i] for i in at]}
        for criterion, levels in (("error", error), ("size", size)):
            for a, target in zip(ANCHORS, want[criterion]):
                i = nearest(levels, target)
                add(name, criterion, a, pics[i], strength=GRID[i], bytes=size[i],
                    parts=len(series[i].nodes), miss=levels[i] - target)
    if baselines:
        for name, pics in (("blurred photo", blurs(t)), ("blurred memory", blurs(full)),
                           ("downsampled photo", thumbnails(t)), ("downsampled memory", thumbnails(full))):
            pics = list(pics)
            error = [psnr(t, p) for p in pics]
            for a, target in zip(ANCHORS, want["error"]):
                i = nearest(error, target)
                add(name, "error", a, pics[i], miss=error[i] - target)
        for a, target in zip(ANCHORS, want["size"]):
            best = bench.codec(t, target, "WEBP")
            if best:
                add("downsampled WebP", "size", a, best["pixels"], bytes=best["gz"], miss=best["gz"] - target)
    return rows


def edges(picture) -> float:
    """Mean size of the steps between neighboring pixels."""
    x = picture.astype(float).mean(2)
    return float(np.abs(np.diff(x, axis=0)).mean() + np.abs(np.diff(x, axis=1)).mean())


def percent_worker(job):
    """The styles at equal strength."""
    from agvm import decay_series, encode_image, render_memory, styles
    path, methods, detail, _ = job
    t = bench.load(path)
    h, w = t.shape[:2]
    memory = encode_image(t, detail=detail)
    full, sharp = render_memory(memory, (w, h)), edges(t)
    rows = [{"image": path.name, "method": n, "criterion": "none", "anchor": 0.0, "pixels": p,
             "edges": edges(p) / sharp} for n, p in (("photo", t), ("memory", full))]
    for name, (style, spread, order, *blur) in methods.items():
        styles.DEFOCUS = blur[0] if blur else styles.DEFOCUS
        series = decay_series(memory, ANCHORS, style=style, spread=spread, importance=order)
        for a, m in zip(ANCHORS, series):
            pixels = render_memory(m, (w, h))
            rows.append({"image": path.name, "method": name, "criterion": "percent", "anchor": a,
                         "pixels": pixels, "strength": a, "bytes": core_bytes(m), "parts": len(m.nodes),
                         "miss": 0.0, "edges": edges(pixels) / sharp})
    return rows


class Viewers:
    """Pick the best description, and the closest original, with two models."""

    def __init__(self, items):
        import open_clip
        import torch
        self.torch, self.models = torch, []
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        words = [f"a picture of {c}" for _, _, c in items]
        for arch, weights in VIEWERS:
            model, _, prep = open_clip.create_model_and_transforms(arch, pretrained=weights)
            model = model.eval().to(self.device)
            with torch.no_grad():
                text = model.encode_text(open_clip.get_tokenizer(arch)(words).to(self.device))
            self.models.append((model, prep, (text / text.norm(dim=-1, keepdim=True)).cpu().numpy()))

    def embed(self, k, pics):
        model, prep, _ = self.models[k]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pics), 64):
                x = self.torch.stack([prep(Image.fromarray(p)) for p in pics[i:i + 64]])
                e = model.encode_image(x.to(self.device))
                out.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(out)


def lpips_all(distance, pairs, device):
    """LPIPS for pairs of equal-sized pictures, in batches."""
    torch, out = distance.torch, np.zeros(len(pairs))
    net, by_size = distance.lpips.to(device), {}
    for i, (a, _) in enumerate(pairs):
        by_size.setdefault(a.shape, []).append(i)
    with torch.no_grad():
        for ids in by_size.values():
            for k in range(0, len(ids), 32):
                x, y = (torch.from_numpy(np.stack([pairs[i][j] for i in ids[k:k + 32]])).to(device)
                        .permute(0, 3, 1, 2).float() / 127.5 - 1 for j in (0, 1))
                out[ids[k:k + 32]] = net(x, y).reshape(-1).cpu().numpy()
    return out


def evaluate(split: str, methods, baselines: bool, detail: str = "high", work=worker) -> None:
    from agvm.compare import ssim
    items = photos(split)
    names = [p.name for p, _, _ in items]
    viewers, distance = Viewers(items), bench.Perceptual()
    rows = [r for rs in bench.pool(work, [(p, methods, detail, baselines) for p, _, _ in items], WORKERS)
            for r in rs]
    pics = [r.pop("pixels") for r in rows]
    originals = {r["image"]: p for r, p in zip(rows, pics) if r["method"] == "photo"}
    truth = [names.index(r["image"]) for r in rows]
    for k, tag in enumerate("ab"):
        emb, text = viewers.embed(k, pics), viewers.models[k][2]
        bank = viewers.embed(k, [originals[n] for n in names])
        for r, e, i in zip(rows, emb, truth):
            r[f"caption_{tag}"] = float((text @ e).argmax() == i)
            r[f"identity_{tag}"] = float((bank @ e).argmax() == i)
    groups = {p.name: g for p, g, _ in items}
    pairs = [(originals[r["image"]], p) for r, p in zip(rows, pics)]
    far = lpips_all(distance, pairs, viewers.device) if distance.ok else [None] * len(rows)
    for r, (t, p), d in zip(rows, pairs, far):
        r.update(group=groups[r["image"]], psnr=psnr(t, p), ssim=ssim(t, p), lpips=d)
    bench.save(f"degradation-{split}", rows, detail=detail,
               viewers=[" ".join(v) for v in VIEWERS])
    plain = bench.RESULTS / f"degradation-{split}.json"
    Path(f"{plain}.gz").write_bytes(gzip.compress(plain.read_bytes(), mtime=0))
    plain.unlink()
    report(split)


# -- statistics ------------------------------------------------------------------

METRICS = {"caption": ("caption_a", "caption_b"), "identity": ("identity_a", "identity_b"),
           "ssim": ("ssim",), "lpips": ("lpips",), "psnr": ("psnr",), "bytes": ("bytes",),
           "parts": ("parts",), "miss": ("miss",), "edges": ("edges",),
           "caption_a": ("caption_a",), "caption_b": ("caption_b",)}


class Results:
    def __init__(self, split: str):
        self.data = json.loads(gzip.decompress(
            (bench.RESULTS / f"degradation-{split}.json.gz").read_bytes()))
        self.rows = self.data["rows"]
        self.images = sorted({r["image"] for r in self.rows})
        self.cell = {(r["method"], r["criterion"], r["image"], r["anchor"]): r for r in self.rows}
        self.group = {r["image"]: r["group"] for r in self.rows}

    def methods(self, criterion):
        return list(dict.fromkeys(r["method"] for r in self.rows if r["criterion"] == criterion))

    def grid(self, metric, method, criterion):
        """Photos by levels; NaN where a method cannot reach a level."""
        def get(i, a):
            r = self.cell.get((method, criterion, i, a), {})
            v = [r.get(k) for k in METRICS[metric]]
            return np.nan if None in v else float(np.mean(v))
        return np.array([[get(i, a) for a in ANCHORS] for i in self.images])

    def compare(self, metric, a, b, criterion, seed=0, rounds=10000):
        """Mean of a - b over levels, with a 95% interval and p-value over photos."""
        d = self.grid(metric, a, criterion) - self.grid(metric, b, criterion)
        x = np.nanmean(d, axis=1)
        x = x[~np.isnan(x)]
        rng = np.random.default_rng(seed)
        boot = x[rng.integers(0, len(x), (rounds, len(x)))].mean(1)
        flips = (rng.choice([-1, 1], (rounds, len(x))) * x).mean(1)
        p = (1 + np.sum(np.abs(flips) >= abs(x.mean()) - 1e-12)) / (rounds + 1)
        return x.mean(), *np.percentile(boot, [2.5, 97.5]), p


def holm(ps):
    order, out, worst = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out


# (name, method, against, criterion): the only comparisons that count as findings.
HYPOTHESES = [
    ("H1", "defocus", "remove", "error"),
    ("H2", "defocus", "remove", "size"),
    ("H3", "progressive", "remove", "error"),
    ("H4", "progressive", "remove", "size"),
    ("H5", "defocus", "blurred memory", "error"),
    ("H6", "defocus", "defocus, random order", "size"),
]


def line(*cells):
    print("| " + " | ".join(str(c) for c in cells) + " |")


def header(*cells):
    line(*cells)
    print("|" + "---|" * len(cells))


def report(split: str) -> None:
    R = Results(split)
    pick = R.cell
    base = {m: np.mean([[pick[m, "none", i, 0.0][k] for k in METRICS["caption"]] for i in R.images])
            for m in ("photo", "memory")}
    print(f"\n{len(R.images)} photos. Subject named: photo {base['photo']:.0%}, memory {base['memory']:.0%}")
    if split == "test":
        print("\nPlanned comparisons (subject named, points):\n")
        res = [R.compare("caption", a, b, c) for _, a, b, c in HYPOTHESES]
        header("", "comparison", "at equal", "difference (95% interval)", "p (Holm)")
        for (h, a, b, c), (d, lo, hi, _), p in zip(HYPOTHESES, res, holm([r[3] for r in res])):
            line(h, f"{a} - {b}", c, f"{100 * d:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})", f"{p:.4f}")
    kinds = ("percent",) if split == "percent" else ("error", "size")
    for criterion in kinds:
        print(f"\n### At equal {criterion}: mean over the nine levels\n")
        header("method", "named", "vs remove", "matched", "SSIM", "LPIPS", "PSNR", "bytes", "parts")
        for m in R.methods(criterion):
            v = {k: R.grid(k, m, criterion) for k in ("caption", "identity", "ssim", "lpips", "psnr",
                                                      "bytes", "parts")}

            def show(k, f):
                return "–" if np.isnan(v[k]).all() else f.format(np.nanmean(v[k]))
            d, lo, hi, _ = R.compare("caption", m, "remove", criterion, rounds=4000)
            line(m, show("caption", "{:.1%}"),
                 "" if m == "remove" else f"{100 * d:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})",
                 show("identity", "{:.1%}"), show("ssim", "{:.3f}"), show("lpips", "{:.3f}"),
                 show("psnr", "{:.2f}"), show("bytes", "{:.0f}"), show("parts", "{:.0f}"))
        print(f"\nSubject named, by level (equal {criterion}):\n")
        header("method", *[f"{a:.0%}" for a in ANCHORS])
        for m in R.methods(criterion):
            line(m, *[f"{x:.0%}" for x in np.nanmean(R.grid("caption", m, criterion), 0)])
    if split == "test":
        print("\nEach viewer alone, defocus - remove at equal error:\n")
        for k in ("caption_a", "caption_b"):
            d, lo, hi, _ = R.compare(k, "defocus", "remove", "error")
            who = R.data["viewers"]["ab".index(k[-1])]
            print(f"* {who}: {100 * d:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})")
        print("\nBy kind of picture, subject named at equal error (exploratory):\n")
        show = ("remove", "progressive", "defocus", "blurred memory", "blurred photo")
        header("kind", "photos", *show)
        g = np.array([R.group[i] for i in R.images])
        for kind in dict.fromkeys(g):
            line(kind, (g == kind).sum(),
                 *[f"{np.nanmean(R.grid('caption', m, 'error')[g == kind]):.0%}" for m in show])
    print("\nLargest matching error left:", {c: round(float(np.nanmax([abs(r["miss"]) for r in R.rows
          if r["criterion"] == c and r["method"] != "downsampled WebP"])), 2) for c in kinds})
    if split == "test":
        print("\nOnly where the error was matched within 0.5 dB (exploratory):\n")
        header("method", "pairs left", "vs remove")
        for m in R.methods("error")[1:]:
            d = R.grid("caption", m, "error") - R.grid("caption", "remove", "error")
            d[np.abs(R.grid("miss", m, "error")) > 0.5] = np.nan
            line(m, f"{np.isfinite(d).mean():.0%}", f"{100 * np.nanmean(d):+.1f}")


def disagree() -> None:
    """Does a measure order pictures the way the viewers do? Exploratory."""
    T, P = Results("test"), Results("percent")

    def link(x, y, axis_mean):
        """Correlation after taking out the mean over ``axis_mean`` (what is held constant)."""
        x, y = (v - np.nanmean(v, axis=axis_mean, keepdims=True) for v in (x, y))
        ok = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[ok], y[ok])[0, 1])
    # methods x photos x levels, higher = better for every measure
    names = [m for m in T.methods("error") if "random" not in m]
    named = np.array([T.grid("caption", m, "error") for m in names])
    print("Correlation with the subject being named (positive = the measure agrees with the viewers)\n")
    header("measure", "same method, more or less forgotten", "same photo and error, other method")
    for k, sign in (("lpips", -1), ("ssim", 1), ("psnr", 1)):
        v = sign * np.array([T.grid(k, m, "error") for m in names])
        line(k.upper(), f"{link(v, named, 2):+.2f}",
             "held equal" if k == "psnr" else f"{link(v, named, 0):+.2f}")
    print("\nThe same shapes at the same strength, sharp or out of focus\n")
    header("", "named", "matched", "LPIPS", "SSIM", "PSNR", "edges, photo = 1", "bytes")
    for m in ("remove", "defocus"):
        line(m, *[f.format(np.nanmean(P.grid(k, m, "percent"))) for k, f in (
            ("caption", "{:.1%}"), ("identity", "{:.1%}"), ("lpips", "{:.3f}"), ("ssim", "{:.3f}"),
            ("psnr", "{:.2f}"), ("edges", "{:.2f}"), ("bytes", "{:.0f}"))])
    a, b = (np.array([P.grid(k, "defocus", "percent") - P.grid(k, "remove", "percent")
                      for k in ("caption", "lpips")]))
    print(f"\nOf {a.size} pairs: LPIPS prefers sharp in {(b > 0).mean():.0%}; the viewers prefer out of "
          f"focus in {(a > 0).mean():.0%}, sharp in {(a < 0).mean():.0%}, neither in {(a == 0).mean():.0%}.")


def chart(path=HERE.parent / "docs/images/degradation.svg") -> None:
    """Recognition by level at equal error, with 95% intervals over photos."""
    R = Results("test")
    L, T, W, H = 56, 84, 560, 300
    X, Y = (lambda a: L + W * (a - 0.1) / 0.8), (lambda v: T + H * (1 - v))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {L + W + 40} {T + H + 56}" '
           'font-family="system-ui, sans-serif" font-size="13" fill="#666666">'
           '<title>How often the subject is named, by how much is forgotten, at equal error</title>'
           '<rect width="100%" height="100%" fill="#ffffff"/>'
           f'<text x="{L}" y="26" font-size="16" font-weight="600" fill="#191919">'
           'Defocus keeps the subject longer than removal; plain blur longest</text>'
           f'<text x="{L}" y="46">Subject named by two vision models, 84 photos, equal error at each level. '
           'Bands: 95% intervals</text>']
    for v in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<path d="M{L} {Y(v):.1f}h{W}" stroke="#e6e6e6"/>'
                   f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.0%}</text>')
    for a in ANCHORS:
        out.append(f'<text x="{X(a):.1f}" y="{T + H + 20}" text-anchor="middle">{a:.0%}</text>')
    out.append(f'<text x="{L + W / 2}" y="{T + H + 42}" text-anchor="middle">'
               'Forgotten by hard removal; the others are set to the same error</text>')
    rng, left = np.random.default_rng(0), L
    for m, label, color in (("blurred memory", "plain blur of the memory", "#257de0"),
                            ("defocus", "defocus (experimental)", "#f47230"),
                            ("remove", "remove (default)", "#00b894")):
        g = R.grid("caption", m, "error")
        mean = g.mean(0)
        lo, hi = np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5], axis=0)
        band = [f"{X(a):.1f} {Y(v):.1f}" for a, v in zip(ANCHORS, hi)]
        band += [f"{X(a):.1f} {Y(v):.1f}" for a, v in list(zip(ANCHORS, lo))[::-1]]
        line_ = "L".join(f"{X(a):.1f} {Y(v):.1f}" for a, v in zip(ANCHORS, mean))
        out.append(f'<path d="M{"L".join(band)}Z" fill="{color}" opacity=".12"/>'
                   f'<path d="M{line_}" fill="none" stroke="{color}" stroke-width="2" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')
        out += [f'<circle cx="{X(a):.1f}" cy="{Y(v):.1f}" r="4" fill="{color}" stroke="#fff" '
                'stroke-width="2" paint-order="stroke"/>' for a, v in zip(ANCHORS, mean)]
        out.append(f'<circle cx="{left + 5}" cy="66" r="4" fill="{color}"/>'
                   f'<text x="{left + 15}" y="70" fill="#191919">{label}</text>')
        left += 40 + 7 * len(label)
    path.write_text("\n".join(out) + "\n</svg>\n")


def timing() -> None:
    from agvm import decay_series, encode_image, render_memory
    from agvm.styles import STYLES
    items, out = photos("test")[::12], []
    for path, _, _ in items:
        memory = encode_image(bench.load(path), detail="high")
        spent = {}
        for _ in range(5):                      # the best of five, since other programs only slow it down
            for style in STYLES:
                t0 = time.perf_counter()
                series = decay_series(memory, ANCHORS, style=style)
                t1 = time.perf_counter()
                for m in series:
                    render_memory(m, (512, 512))
                spent.setdefault(style, []).append((t1 - t0, time.perf_counter() - t1))
        for style, runs in spent.items():
            out.append({"image": path.name, "variant": style, "decay9_ms": 1e3 * min(r[0] for r in runs),
                        "render9_ms": 1e3 * min(r[1] for r in runs)})
    bench.save("degradation-timing", out, machine=f"{platform.system()} {platform.machine()}, "
               f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(bench.table(out, ["decay9_ms", "render9_ms"]))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "report"
    if what == "tune":
        evaluate("tune", TUNE, baselines=True)
    elif what == "tune2":
        evaluate("tune2", TUNE2, baselines=True)
    elif what == "test":
        evaluate("test", TEST, baselines=True)
    elif what == "percent":
        evaluate("percent", TEST, baselines=False, work=percent_worker)
    elif what == "chart":
        chart()
    elif what == "disagree":
        disagree()
    elif what == "timing":
        timing()
    elif what == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else "test")
    else:
        sys.exit(__doc__)
