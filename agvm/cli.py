"""Command-line interface: ``agvm <subcommand>`` or ``python -m agvm``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from . import __version__
from . import compare as cmp_mod
from . import decay as decay_mod
from . import recall as recall_mod
from . import update as update_mod
from .encoder import MODES, encode_image, encode_rgbd
from .images import load_image_rgb
from .importance import IMPORTANCE_MODELS
from .io import SUFFIXES, json_safe, load_memory, save_memory
from .memory import Memory
from .render import render_layers, render_memory, render_rgbd
from .shapefit import DETAIL_LEVELS
from .shapes import SHAPE_KINDS
from .styles import DEFAULT_SPREAD, DEFAULT_STYLE, STYLES, parse_style

SAMPLES = str(Path(__file__).resolve().parent / "sample_images")
MAX_SIDE = 16384


# ---------------------------------------------------------------------------
# helpers


def _save_png(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(arr).save(path)


def _size(text: str) -> Tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must look like 640x480, got {text!r}") from None
    if not (0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE):
        raise argparse.ArgumentTypeError(f"each side must be between 1 and {MAX_SIDE}")
    return w, h


def _number(kind, low, high=None):
    def parse(text: str):
        try:
            v = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        if not v >= low or (high is not None and v > high):
            span = f">= {low}" if high is None else f"between {low} and {high}"
            raise argparse.ArgumentTypeError(f"must be {span}, got {text}")
        return v
    return parse


def _style(text: str) -> str:
    try:
        parse_style(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return text


def _stem(path: str) -> str:
    for suffix in SUFFIXES[::-1]:
        if path.endswith(suffix):
            return path[: -len(suffix)]
    return os.path.splitext(path)[0]


def _default_memory_path(image_path: str) -> str:
    return os.path.join("memories", os.path.splitext(os.path.basename(image_path))[0] + ".json")


def _native_size(mem: Memory) -> Tuple[int, int]:
    w, h = map(int, mem.metrics.get("source_size") or (256, 256))
    if min(w, h) < 1 or w * h > 50_000_000:
        raise ValueError(f"the memory asks for {w}x{h} pixels; choose a size with --size")
    return w, h


def _db(value: Optional[float]) -> str:
    return "inf" if value is None else f"{value:.2f}"


def _progress(done: int, total: int) -> None:
    if sys.stderr.isatty():
        end = "\n" if done >= total else ""
        print(f"\r  placing shapes {done}/{total}", end=end, file=sys.stderr, flush=True)


def _encode(args: argparse.Namespace, path: str) -> Memory:
    return encode_image(
        path, mode=args.mode, detail=args.detail, shapes=args.shapes,
        kinds=tuple(args.kinds), focus=args.focus, seed=args.seed, max_depth=args.max_depth,
        max_residual_layers=args.max_residuals, share=args.share, progress=_progress)


# ---------------------------------------------------------------------------
# subcommands


def cmd_encode(args) -> int:
    mem = _encode(args, args.image)
    out = save_memory(mem, args.output or _default_memory_path(args.image))
    m = mem.metrics
    print(f"encoded -> {out} ({os.path.getsize(out)} bytes)")
    print(f"  psnr={_db(m['psnr'])}dB ssim={m['ssim']:.3f} mse={m['mse']:.5f} "
          f"complexity={m['complexity_total']} nodes={m['node_count']} shared={m['shared_nodes']}")
    return 0


def _memory_from(args) -> Memory:
    if args.input.endswith(SUFFIXES):
        return load_memory(args.input)
    return encode_image(args.input, detail=args.detail, progress=_progress)


def cmd_styles(args) -> int:
    from .animation import style_sheet
    sheet = style_sheet(_memory_from(args), args.strengths, args.styles, args.size,
                        args.importance, args.spread)
    out = args.output or os.path.basename(_stem(args.input)) + ".styles.png"
    _save_png(out, sheet)
    print(f"{len(args.styles)} styles at {len(args.strengths)} strengths -> {out}")
    return 0


def cmd_forget(args) -> int:
    from .animation import fitted_size, forgetting_frames, save_animation
    mem = _memory_from(args)
    still = args.output is not None and args.output.lower().endswith((".png", ".jpg", ".jpeg"))
    count = args.frames or (7 if still else 24)
    size = args.size or fitted_size(mem, 240 if still else 480)
    out = args.output or os.path.basename(_stem(args.input)) + ".forget.gif"
    save_animation(out, forgetting_frames(mem, count, size, args.importance, args.style, args.spread),
                   frame_ms=args.frame_ms, bounce=not args.no_bounce)
    print(f"forgetting sequence ({count} frames, {size[0]}x{size[1]}) -> {out}")
    return 0


def _depth_pseudocolor(depth: np.ndarray) -> np.ndarray:
    """Dark blue (far) through teal to yellow (near); black where empty."""
    z = np.clip((np.nan_to_num(depth, nan=-1.0) + 1.0) * 0.5, 0.0, 1.0)
    rgb = np.stack([2.0 * z - 0.5, z, 1.0 - 1.5 * z], axis=-1)
    rgb = np.where(np.isnan(depth)[..., None], 0.0, np.clip(rgb, 0, 1))
    return (rgb * 255).astype(np.uint8)


def cmd_encode_rgbd(args) -> int:
    mem = encode_rgbd(args.rgb, args.depth, k=args.k)
    out = save_memory(mem, args.output or _stem(_default_memory_path(args.rgb)) + ".rgbd.json")
    m = mem.metrics
    depth = "n/a" if m["depth_mse"] is None else f"{m['depth_mse']:.5f}"
    print(f"encoded-rgbd -> {out}")
    print(f"  psnr={_db(m['psnr'])}dB mse={m['mse']:.5f} depth_mse={depth} "
          f"layers={m['k_clusters']} complexity={m['complexity_total']}")
    return 0


def cmd_render_rgbd(args) -> int:
    mem = load_memory(args.memory)
    if mem.dims != 3:
        raise ValueError(f"{args.memory} is a 2D memory; use `agvm render`")
    size = args.size or _native_size(mem)
    rgb, depth = render_rgbd(mem, size=size)
    rgb_out = args.output or _stem(args.memory) + ".rgb.png"
    depth_out = args.depth_output or _stem(args.memory) + ".depth.png"
    _save_png(rgb_out, rgb)
    _save_png(depth_out, _depth_pseudocolor(depth))
    print(f"rendered {size[0]}x{size[1]} rgb -> {rgb_out}")
    print(f"rendered {size[0]}x{size[1]} depth -> {depth_out}")
    return 0


def cmd_render(args) -> int:
    mem = load_memory(args.memory)
    size = args.size or _native_size(mem)
    img = render_layers(mem, size=size) if args.layers else render_memory(mem, size=size)
    out = args.output or _stem(args.memory) + (".layers.png" if args.layers else ".recon.png")
    _save_png(out, img)
    print(f"rendered {size[0]}x{size[1]} -> {out}")
    return 0


def cmd_compare(args) -> int:
    mem = load_memory(args.memory)
    target = load_image_rgb(args.image)
    recon = render_memory(mem, size=(target.shape[1], target.shape[0]))
    print(json.dumps(json_safe(cmp_mod.compare_images(target, recon)), indent=2))
    if args.output:
        _save_png(args.output, cmp_mod.diff_image(target, recon))
        print(f"diff image -> {args.output}", file=sys.stderr)
    return 0


def cmd_decay(args) -> int:
    mem = load_memory(args.memory)
    how = {"importance": args.importance, "style": args.style, "spread": args.spread}
    if args.strength is None:
        level = 1 if args.level is None else args.level
        decayed, tag = decay_mod.apply_decay(mem, level, **how), str(level)
    else:
        decayed = decay_mod.apply_decay(mem, strength=args.strength, **how)
        tag = f"{args.strength:g}"
    out = save_memory(decayed, args.output or f"{_stem(args.memory)}.decay{tag}.json")
    print(f"decay {tag}: complexity {mem.total_complexity()} -> "
          f"{decayed.total_complexity()} ({out})")
    return 0


def cmd_update(args) -> int:
    mem = load_memory(args.memory)
    node = mem.root_id if args.node == "root" else args.node
    evidence = [e.strip() for e in args.evidence.split(",") if e.strip()]
    nid = update_mod.add_interpretation(mem, node, args.concept, evidence)
    out = save_memory(mem, args.output or args.memory)
    print(f"added interpretation {nid} (concept={args.concept}) -> {out}")
    return 0


def cmd_summary(args) -> int:
    mem = load_memory(args.memory)
    print(json.dumps(json_safe(recall_mod.summarize(mem)), indent=2, default=str))
    issues = recall_mod.validate(mem)
    for i in issues:
        print(f"validation issue: {i}", file=sys.stderr)
    return 1 if issues else 0


def cmd_recall(args) -> int:
    if not os.path.isdir(args.dir):
        raise FileNotFoundError(f"no such directory: {args.dir}")
    listing = recall_mod.list_memories(args.dir, with_concepts=args.with_concepts)
    print(json.dumps(json_safe(listing), indent=2, default=str))
    return 0


def cmd_gallery(args) -> int:
    from .gallery import build_gallery_from_dirs
    sheet = build_gallery_from_dirs(args.samples, args.memories, cell_size=args.cell)
    out = args.output or os.path.join("outputs", "gallery.png")
    _save_png(out, sheet)
    print(f"gallery -> {out} ({sheet.shape[1]}x{sheet.shape[0]})")
    return 0


def cmd_inspect(args) -> int:
    from .inspect import render_dag_diagram
    diagram = render_dag_diagram(load_memory(args.memory), max_nodes=args.max_nodes)
    out = args.output or _stem(args.memory) + ".tree.png"
    _save_png(out, diagram)
    print(f"diagram {diagram.shape[1]}x{diagram.shape[0]} -> {out}")
    return 0


def cmd_validate(args) -> int:
    """Encode every sample and print a table; writes files only when asked."""
    if not os.path.isdir(args.samples):
        raise FileNotFoundError(f"no such directory: {args.samples}")
    names = sorted(n for n in os.listdir(args.samples) if n.lower().endswith(".png"))
    if not names:
        raise FileNotFoundError(f"no .png files in {args.samples}")
    failed = 0
    print(f"{'image':40s} {'psnr':>7s} {'ssim':>6s} {'cmpx':>6s} {'nodes':>6s} {'shrd':>5s}  types")
    for name in names:
        src, stem = os.path.join(args.samples, name), os.path.splitext(name)[0]
        mem = encode_image(src, mode=args.mode, detail=args.detail)
        if args.memories:
            save_memory(mem, os.path.join(args.memories, stem + ".json"))
        if args.outputs:
            target = load_image_rgb(src)
            recon = render_memory(mem, size=(target.shape[1], target.shape[0]))
            _save_png(os.path.join(args.outputs, stem + ".recon.png"), recon)
            _save_png(os.path.join(args.outputs, stem + ".diff.png"),
                      cmp_mod.diff_image(target, recon))
        m = mem.metrics
        types = ",".join(sorted({n.type for n in mem.nodes.values()}))
        print(f"{name:40s} {_db(m['psnr']):>7s} {m['ssim']:>6.3f} {m['complexity_total']:>6d} "
              f"{m['node_count']:>6d} {m['shared_nodes']:>5d}  {types}", flush=True)
        for issue in recall_mod.validate(mem):
            failed += 1
            print(f"  issue: {issue}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agvm", description="Store pictures as small, readable programs that can forget.")
    p.add_argument("--version", action="version", version=f"agvm {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def command(name, func, text):
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(func=func)
        return c

    def detail_option(c):
        c.add_argument("--detail", choices=tuple(DETAIL_LEVELS), default="medium",
                       help="shape budget: " + ", ".join(
                           f"{k}={d.shapes}" for k, d in DETAIL_LEVELS.items()) + " (default medium)")

    def importance_option(c):
        c.add_argument("--importance", choices=IMPORTANCE_MODELS,
                       default=decay_mod.DEFAULT_IMPORTANCE,
                       help="what counts as important (default %(default)s)")

    def style_option(c):
        c.add_argument("--style", type=_style, default=DEFAULT_STYLE, metavar="NAME",
                       help="experimental: how shapes are forgotten: " + ", ".join(STYLES)
                       + ", or a combination such as soften+fade (default %(default)s)")
        spread_option(c)

    def spread_option(c):
        c.add_argument("--spread", type=_number(float, 0.01), default=DEFAULT_SPREAD, metavar="S",
                       help="experimental: how long shapes linger in the gradual styles (default 1)")

    e = command("encode", cmd_encode, "Encode an image into a memory (JSON).")
    e.add_argument("image")
    e.add_argument("-o", "--output", help="default memories/<name>.json; .json.gz also works")
    e.add_argument("--mode", choices=MODES, default="auto",
                   help="auto = whole-image structure plus shapes (default)")
    detail_option(e)
    e.add_argument("--shapes", type=_number(int, 0), metavar="N",
                   help="exact shape budget, overriding --detail")
    e.add_argument("--kinds", nargs="+", choices=SHAPE_KINDS, default=list(SHAPE_KINDS),
                   help="which shapes may be used")
    e.add_argument("--focus", type=_number(float, 0, 1), default=0.0, metavar="F",
                   help="0-1: favor visually salient areas (default 0)")
    e.add_argument("--seed", type=_number(int, 0), default=0)
    e.add_argument("--max-depth", type=_number(int, 0), default=2,
                   help="nesting depth of threshold splits (default 2)")
    e.add_argument("--max-residuals", type=_number(int, 0), default=1, metavar="N",
                   help="soft blobs the structure stage may stack per region (default 1)")
    e.add_argument("--share", action=argparse.BooleanOptionalAction, default=True,
                   help="store repeated structure once (default on)")

    f = command("forget", cmd_forget, "Animate an image or memory being forgotten.")
    f.add_argument("input", help="image, or a memory .json")
    f.add_argument("-o", "--output", help=".gif or .webp animation, or a .png/.jpg strip")
    f.add_argument("--frames", type=_number(int, 2, 200), help="default 24 (7 for a strip)")
    f.add_argument("--frame-ms", type=_number(int, 20), default=120)
    f.add_argument("--no-bounce", action="store_true", help="do not play backwards at the end")
    f.add_argument("--size", type=_size, metavar="WxH")
    detail_option(f)
    importance_option(f)
    style_option(f)

    st = command("styles", cmd_styles,
                 "Experimental: compare ways of forgetting side by side in one picture.")
    st.add_argument("input", help="image, or a memory .json")
    st.add_argument("-o", "--output", help="default <name>.styles.png")
    st.add_argument("--styles", nargs="+", type=_style, default=list(STYLES), metavar="NAME")
    st.add_argument("--strengths", nargs="+", type=_number(float, 0, 1), metavar="S",
                    default=[0, 0.2, 0.35, 0.5, 0.65, 0.8])
    st.add_argument("--size", type=_size, metavar="WxH", help="size of each picture")
    detail_option(st)
    importance_option(st)
    spread_option(st)

    r = command("render", cmd_render, "Render a memory to an image at any size.")
    r.add_argument("memory")
    r.add_argument("-o", "--output")
    r.add_argument("--size", type=_size, metavar="WxH", help="default: size of the source image")
    r.add_argument("--layers", action="store_true", help="show each layer side by side")

    d = command("decay", cmd_decay, "Forget: write a simplified copy of a memory.")
    d.add_argument("memory")
    g = d.add_mutually_exclusive_group()
    g.add_argument("--level", type=_number(int, 1, decay_mod.MAX_LEVEL),
                   help="1 (slight, default) to 6 (one color)")
    g.add_argument("--strength", type=_number(float, 0, 1), help="0 to 1, finer than --level")
    importance_option(d)
    style_option(d)
    d.add_argument("-o", "--output")

    c = command("compare", cmd_compare, "Measure a memory's render against an image.")
    c.add_argument("image")
    c.add_argument("memory")
    c.add_argument("-o", "--output", help="also write target | render | difference as a PNG")

    s = command("summary", cmd_summary, "Print what a memory contains and check it.")
    s.add_argument("memory")

    i = command("inspect", cmd_inspect, "Draw a memory's node graph as a PNG.")
    i.add_argument("memory")
    i.add_argument("-o", "--output")
    i.add_argument("--max-nodes", type=_number(int, 1), default=60,
                   help="draw at most this many nodes (default 60)")

    u = command("update", cmd_update, "Attach a named concept without altering the evidence.")
    u.add_argument("memory")
    u.add_argument("--node", required=True, help="node to attach to, or 'root'")
    u.add_argument("--concept", required=True)
    u.add_argument("--evidence", default="", help="comma-separated node ids")
    u.add_argument("-o", "--output", help="default: update the file in place")

    rc = command("recall", cmd_recall, "List the memories in a directory.")
    rc.add_argument("--dir", default="memories")
    rc.add_argument("--with-concepts", action="store_true")

    v = command("validate", cmd_validate, "Encode the bundled samples and print a report.")
    v.add_argument("--samples", default=SAMPLES, help="directory of PNGs (default: bundled)")
    v.add_argument("--mode", choices=MODES, default="structure")
    detail_option(v)
    v.add_argument("--memories", help="also save memories here")
    v.add_argument("--outputs", help="also save reconstructions and diffs here")

    ga = command("gallery", cmd_gallery, "Contact sheet: target | reconstruction | difference.")
    ga.add_argument("--samples", default=SAMPLES)
    ga.add_argument("--memories", help="directory of matching memories (default: encode now)")
    ga.add_argument("-o", "--output")
    ga.add_argument("--cell", type=_number(int, 16, 2048), default=256)

    er = command("encode-rgbd", cmd_encode_rgbd,
                 "Experimental: encode an image plus depth map as flat layers in depth.")
    er.add_argument("rgb")
    er.add_argument("depth", help="grayscale, 8 or 16 bit; black is farthest")
    er.add_argument("-o", "--output")
    er.add_argument("-k", type=_number(int, 1, 64), default=3, help="depth layers (default 3)")

    rr = command("render-rgbd", cmd_render_rgbd,
                 "Experimental: render a 3D memory to color and depth images.")
    rr.add_argument("memory")
    rr.add_argument("-o", "--output")
    rr.add_argument("--depth-output")
    rr.add_argument("--size", type=_size, metavar="WxH")
    return p


def _quiet_false_warnings() -> None:
    """Hide warnings that NumPy raises for flawless matrix products on some Macs.

    NumPy 2.0 to 2.3.0 with Apple's Accelerate library reports division by zero
    and overflow even for a product of ones. Only where that happens are such
    messages about AGVM's own products hidden, and only on the command line.
    """
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        np.ones((300, 300)) @ np.ones((300, 4))
    if seen:
        warnings.filterwarnings("ignore", ".* encountered in matmul", RuntimeWarning, r"agvm\.")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _quiet_false_warnings()
    try:
        return args.func(args)
    except KeyError as exc:
        message = str(exc.args[0]) if exc.args else str(exc)
    except FileNotFoundError as exc:
        message = f"no such file: {exc.filename}" if exc.filename else str(exc)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        message = str(exc)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    print(f"agvm: error: {message}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
