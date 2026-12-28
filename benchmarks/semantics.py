"""Does the subject of a picture survive forgetting? An automatic, exploratory test.

    python benchmarks/semantics.py run      # needs the bench extras and the corpus
    python benchmarks/semantics.py report   # Markdown tables from the saved results

A CLIP model stands in for a viewer. For every forgotten picture it answers:

* ``caption``: which of 28 one-line descriptions fits best? (chance 1/28)
* ``identity``: which of the 28 original photos is closest? (chance 1/28)

Criteria, fixed before the results were seen:

* **Survives** at a strength: the caption hit rate is at least half the rate
  on the untouched photos, and the lower end of its 95% Wilson interval is
  above chance.
* **Half-life**: the first strength at which the caption hit rate falls to
  half the rate on the untouched photos (linear interpolation).

``docs/EVALUATION.md`` says what this can and cannot show.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as bench  # noqa: E402

STRENGTHS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
STRATEGIES = ("error", "structure", "saliency", "area", "random")

# (group, description), written by an AI assistant from the originals only.
PHOTOS = {
    "astronaut.png": ("people", "an astronaut in an orange suit"),
    "chelsea.png": ("things", "the face of a cat"),
    "coffee.png": ("things", "a cup of coffee on a saucer"),
    "rocket.jpg": ("things", "a rocket on a launch pad at night"),
    "kodim01.png": ("buildings", "a stone house with red shutters"),
    "kodim02.png": ("buildings", "a red wooden door with a latch"),
    "kodim03.png": ("things", "colorful caps hanging on a wall"),
    "kodim04.png": ("people", "a woman in a red hat"),
    "kodim05.png": ("people", "motocross riders lined up at the start"),
    "kodim06.png": ("water", "an old boat anchored off a coast"),
    "kodim07.png": ("buildings", "a window with shutters and hibiscus flowers"),
    "kodim08.png": ("buildings", "a row of half-timbered houses"),
    "kodim09.png": ("water", "sailboats with colorful spinnakers"),
    "kodim10.png": ("water", "a racing yacht with tall white sails"),
    "kodim11.png": ("water", "a small boat moored at a wooden pier"),
    "kodim12.png": ("people", "a couple walking on a beach"),
    "kodim13.png": ("water", "a mountain stream in a forest"),
    "kodim14.png": ("people", "people rafting on white water"),
    "kodim15.png": ("people", "a child with face paint"),
    "kodim16.png": ("water", "a tropical island with palm trees on the horizon"),
    "kodim17.png": ("things", "a statue holding a ball"),
    "kodim18.png": ("people", "a woman in a long dark dress outdoors"),
    "kodim19.png": ("buildings", "a lighthouse behind a white picket fence"),
    "kodim20.png": ("things", "a propeller airplane on grass"),
    "kodim21.png": ("buildings", "a lighthouse on a rocky shore"),
    "kodim22.png": ("buildings", "a red barn by a pond"),
    "kodim23.png": ("things", "two parrots"),
    "kodim24.png": ("buildings", "a house with painted murals on its walls"),
}


def _psnr(a, b) -> float:
    err = np.mean((a / 255.0 - b / 255.0) ** 2)
    return float(-10 * np.log10(max(err, 1e-10)))


def blurred_to(target: np.ndarray, psnr: float) -> np.ndarray:
    """The original, blurred until it is as far off in PSNR as a forgotten one."""
    im, lo, hi = Image.fromarray(target), 0.0, float(max(target.shape))
    out = target
    for _ in range(14):
        mid = (lo + hi) / 2
        out = np.asarray(im.filter(ImageFilter.GaussianBlur(mid)))
        lo, hi = (mid, hi) if _psnr(out, target) > psnr else (lo, mid)
    return out


def worker(job):
    from agvm import add_interpretation, decay_series, encode_image, render_memory
    from agvm.shapes import SHAPE_KINDS, geometry
    path, detail = job
    t = bench.load(path)
    h, w = t.shape[:2]
    memory = encode_image(t, detail=detail)
    center = (slice(h // 4, h - h // 4), slice(w // 4, w - w // 4))
    rows = []

    def add(name, strength, pixels, **extra):
        rows.append({"image": path.name, "detail": detail, "strategy": name,
                     "strength": strength, "pixels": pixels, "psnr": _psnr(t, pixels),
                     "center_psnr": _psnr(t[center], pixels[center]), **extra})

    # Shapes in the middle half of the frame, which a person might name.
    middle = []
    for n in memory.nodes.values():
        if n.type in SHAPE_KINDS:
            g = geometry(n.type, n.params)
            c = g.reshape(3, 2).mean(0) if n.type == "triangle" else g[:2]
            if abs(c[0]) <= 0.5 and abs(c[1]) <= 0.5:
                middle.append(n.id)

    def forget(name, mem, **kw):
        for s, m in zip(STRENGTHS, decay_series(mem, STRENGTHS, **kw)):
            add(name, s, render_memory(m, (w, h)), parts=len(m.nodes),
                evidence_left=sum(i in m.nodes for i in middle) / max(1, len(middle)))

    for strategy in STRATEGIES if detail in ("medium", "high") else ("error",):
        forget(strategy, memory, importance=strategy)
    if detail == "high":
        for r in [r for r in rows if r["strategy"] == "error"]:
            add("blur, same PSNR", r["strength"], blurred_to(t, r["psnr"]))
        add_interpretation(memory, memory.root_id, "middle", middle)
        forget("error, middle labeled", memory)
    return rows


def run() -> None:
    import open_clip
    files = [f for f in bench.corpus() if f.name in PHOTOS]
    per = bench.Perceptual()
    if not per.ok:
        sys.exit("this test needs the bench extras: pip install -e '.[bench]'")
    names = [f.name for f in files]
    bank = per.embed([bench.load(f) for f in files])
    with per.torch.no_grad():
        tokens = open_clip.get_tokenizer("ViT-B-32")([f"a picture of {PHOTOS[n][1]}" for n in names])
        text = per.clip.encode_text(tokens)
        text = (text / text.norm(dim=-1, keepdim=True)).numpy()
    rows = [{"image": n, "detail": "original", "strategy": "none", "strength": 0.0, "embedding": e}
            for n, e in zip(names, bank)]
    jobs = [(f, d) for d in ("high", "medium", "low", "sketch") for f in files]
    made = [r for rs in bench.pool(worker, jobs, 6) for r in rs]
    for r, e in zip(made, per.embed([r["pixels"] for r in made])):
        del r["pixels"]
        r["embedding"] = e
    for r in rows + made:
        e, k = r.pop("embedding"), names.index(r["image"])
        r["group"] = PHOTOS[r["image"]][0]
        r["caption"] = float((text @ e).argmax() == k)
        r["identity"] = float((bank @ e).argmax() == k)
    bench.save("semantics", rows + made)
    report()


def wilson_low(rate: float, n: int) -> float:
    z = 1.96
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    return (rate + z * z / (2 * n) - half) / (1 + z * z / n)


def half_life(curve, ceiling) -> float:
    """First strength at which the curve falls to half the ceiling."""
    for i, v in enumerate(curve):
        if v <= ceiling / 2:
            if i == 0:
                return 0.0
            a, step = curve[i - 1], STRENGTHS[i] - STRENGTHS[i - 1]
            return STRENGTHS[i - 1] + (a - ceiling / 2) / (a - v) * step
    return 1.0


def report() -> None:
    rows = json.loads((bench.RESULTS / "semantics.json").read_text())["rows"]
    base = {r["image"]: r for r in rows if r["detail"] == "original"}
    names, n = sorted(base), len(base)
    untouched = np.array([base[i]["caption"] for i in names])
    ceiling = untouched.mean()
    cells = {(r["detail"], r["strategy"], r["image"], r["strength"]): r for r in rows}
    variants = list(dict.fromkeys((r["detail"], r["strategy"]) for r in rows if r["detail"] != "original"))

    def grid(metric, d, st):
        return np.array([[cells[d, st, i, s][metric] for s in STRENGTHS] for i in names])

    def line(first, values, *rest):
        print("| " + " | ".join([*first, *values, *rest]) + " |")

    def header(*names_):
        line(names_, [])
        print("|" + "---|" * len(names_))

    shown = [0, 1, 2, 3, 4, 5, 6, 8, 10]
    ticks = [f"{STRENGTHS[i]:.0%}" for i in shown]
    rng = np.random.default_rng(0)
    print(f"\nCaption hits on the untouched photos: {ceiling:.0%}\n")
    header("detail", "strategy", *ticks, "half-life (95% interval)", "survives up to")
    for d, st in variants:
        by = grid("caption", d, st)
        c, boot = by.mean(0), []
        for _ in range(2000):
            i = rng.integers(0, n, n)
            boot.append(half_life(by[i].mean(0), untouched[i].mean()))
        last = "never"
        for s, v in zip(STRENGTHS, c):
            if v < ceiling / 2 or wilson_low(v, n) <= 1 / n:
                break
            last = f"{s:.0%}"
        lo, hi = np.percentile(boot, [2.5, 97.5])
        line([d, st], [f"{c[i]:.0%}" for i in shown],
             f"{half_life(c, ceiling):.2f} ({lo:.2f} to {hi:.2f})", last)

    print("\nBy kind of picture (`high`, `error`):\n")
    header("kind", "photos", "untouched", *ticks[:7])
    by = grid("caption", "high", "error")
    for g in dict.fromkeys(base[i]["group"] for i in names):
        m = np.array([base[i]["group"] == g for i in names])
        line([g, str(m.sum()), f"{untouched[m].mean():.0%}"], [f"{by[m].mean(0)[i]:.0%}" for i in shown[:7]])

    print("\nMean over strengths 10% to 90% at `high`, difference from `error`:\n")
    header("strategy", "caption hits", "identity hits")
    for d, st in variants:
        if d == "high" and st != "error":
            out = []
            for metric in ("caption", "identity"):
                x = (grid(metric, d, st) - grid(metric, d, "error"))[:, 1:-1].mean(1)
                b = [x[rng.integers(0, n, n)].mean() for _ in range(4000)]
                lo, hi = 100 * np.percentile(b, [2.5, 97.5])
                out.append(f"{100 * x.mean():+.1f} points ({lo:+.1f} to {hi:+.1f})")
            line([st], out)

    print("\nLabeling the shapes in the middle of the frame (`high`):\n")
    header("", *ticks[:-1])
    for metric, name, fmt in (("evidence_left", "labeled parts left", "{:.0%}"),
                              ("center_psnr", "PSNR of the middle", "{:.1f}"),
                              ("psnr", "PSNR of the whole", "{:.1f}")):
        for st, tag in (("error", "without label"), ("error, middle labeled", "with label")):
            c = grid(metric, "high", st).mean(0)
            line([f"{name}, {tag}"], [fmt.format(c[i]) for i in shown[:-1]])


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
