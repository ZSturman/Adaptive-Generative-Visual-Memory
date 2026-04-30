"""Command-line interface: ``python -m agvm <subcommand> ...``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from . import compare as cmp_mod
from . import decay as decay_mod
from . import gallery as gallery_mod
from . import inspect as inspect_mod
from . import recall as recall_mod
from . import update as update_mod
from .encoder import encode_image, encode_rgbd, load_image_rgb
from .io import load_memory, save_memory
from .render import render_memory, render_rgbd


# ---------------------------------------------------------------------------
# helpers

def _save_png(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    Image.fromarray(arr).save(path)


def _parse_size(s: Optional[str], default: Tuple[int, int]) -> Tuple[int, int]:
    if not s:
        return default
    if "x" not in s:
        raise argparse.ArgumentTypeError(f"size must look like WxH, got {s!r}")
    w, h = s.lower().split("x", 1)
    return int(w), int(h)


# ---------------------------------------------------------------------------
# subcommands

def cmd_encode(args: argparse.Namespace) -> int:
    mem = encode_image(args.image, max_depth=args.max_depth,
                       max_residual_layers=args.max_residuals,
                       share=args.share)
    out = args.output or _default_memory_path(args.image)
    save_memory(mem, out)
    print(f"encoded -> {out}")
    print(f"  mse={mem.metrics['mse']:.5f} psnr={mem.metrics['psnr']:.2f}dB "
          f"complexity={mem.metrics['complexity_total']} nodes={len(mem.nodes)} "
          f"shared={mem.metrics.get('shared_nodes', 0)}")
    return 0


def _depth_pseudocolor(depth: np.ndarray) -> np.ndarray:
    """Phase 4: turn a depth buffer into an inspectable RGB image.

    NaN (no contributor) is rendered black; values are linearly mapped
    from [-1, +1] to a viridis-style ramp where the foreground (z=+1)
    is bright/yellow and the background (z=-1) is dark blue.
    """
    h, w = depth.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = ~np.isnan(depth)
    if not valid.any():
        return out
    z = np.clip((depth[valid] + 1.0) * 0.5, 0.0, 1.0)
    # Cheap 3-stop ramp: dark blue (0) -> teal (0.5) -> yellow (1).
    r = np.clip(2.0 * z - 0.5, 0, 1)
    g = np.clip(z, 0, 1)
    b = np.clip(1.0 - 1.5 * z, 0, 1)
    out[valid, 0] = (r * 255).astype(np.uint8)
    out[valid, 1] = (g * 255).astype(np.uint8)
    out[valid, 2] = (b * 255).astype(np.uint8)
    return out


def cmd_encode_rgbd(args: argparse.Namespace) -> int:
    mem = encode_rgbd(args.rgb, args.depth, k=args.k)
    out = args.output or _default_memory_path(args.rgb).replace(".json", ".rgbd.json")
    save_memory(mem, out)
    print(f"encoded-rgbd -> {out}")
    dm = mem.metrics.get("depth_mse", float("nan"))
    print(f"  mse={mem.metrics['mse']:.5f} psnr={mem.metrics['psnr']:.2f}dB "
          f"depth_mse={dm:.5f} k={mem.metrics.get('k_clusters', '?')} "
          f"complexity={mem.metrics['complexity_total']} nodes={len(mem.nodes)}")
    return 0


def cmd_render_rgbd(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    if mem.dims != 3:
        print(f"warning: memory is dims={mem.dims}, not 3", file=sys.stderr)
    size = _parse_size(args.size, tuple(mem.metrics.get("source_size", [256, 256])))
    rgb, depth = render_rgbd(mem, size=size)
    rgb_out = args.output or os.path.splitext(args.memory)[0] + ".rgb.png"
    depth_out = args.depth_output or os.path.splitext(args.memory)[0] + ".depth.png"
    _save_png(rgb_out, rgb)
    _save_png(depth_out, _depth_pseudocolor(depth))
    print(f"rendered {size[0]}x{size[1]} rgb -> {rgb_out}")
    print(f"rendered {size[0]}x{size[1]} depth -> {depth_out}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    size = _parse_size(args.size, tuple(mem.metrics.get("source_size", [256, 256])))
    if args.layers:
        from .render import render_layers
        img = render_layers(mem, size=size)
    else:
        img = render_memory(mem, size=size)
    out = args.output or os.path.splitext(args.memory)[0] + (
        ".layers.png" if args.layers else ".recon.png"
    )
    _save_png(out, img)
    print(f"rendered {size[0]}x{size[1]} -> {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    target = load_image_rgb(args.image)
    H, W = target.shape[:2]
    recon = render_memory(mem, size=(W, H))
    metrics = cmp_mod.compare_images(target, recon)
    print(json.dumps(metrics, indent=2))
    if args.output:
        diff = cmp_mod.diff_image(target, recon)
        _save_png(args.output, diff)
        print(f"diff image -> {args.output}", file=sys.stderr)
    return 0


def cmd_decay(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    decayed = decay_mod.apply_decay(mem, level=args.level)
    out = args.output or os.path.splitext(args.memory)[0] + f".decay{args.level}.json"
    save_memory(decayed, out)
    print(f"decay level {args.level}: complexity {mem.total_complexity()} -> "
          f"{decayed.total_complexity()} ({out})")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    evidence = [e for e in (args.evidence or "").split(",") if e]
    nid = update_mod.add_interpretation(mem, args.node, args.concept, evidence)
    out = args.output or args.memory
    save_memory(mem, out)
    print(f"added interpretation {nid} (concept={args.concept}) -> {out}")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    print(json.dumps(recall_mod.summarize(mem), indent=2, default=str))
    issues = recall_mod.validate(mem)
    if issues:
        print("VALIDATION ISSUES:")
        for i in issues:
            print(f"  - {i}")
        return 1
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    listing = recall_mod.list_memories(args.dir, with_concepts=args.with_concepts)
    print(json.dumps(listing, indent=2, default=str))
    return 0


def cmd_gallery(args: argparse.Namespace) -> int:
    sheet = gallery_mod.build_gallery_from_dirs(
        args.samples, args.memories, cell_size=args.cell
    )
    out = args.output or os.path.join("outputs", "gallery.png")
    _save_png(out, sheet)
    print(f"gallery -> {out} ({sheet.shape[1]}x{sheet.shape[0]})")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    mem = load_memory(args.memory)
    diagram = inspect_mod.render_dag_diagram(mem)
    out = args.output or os.path.splitext(args.memory)[0] + ".tree.png"
    _save_png(out, diagram)
    print(f"diagram {diagram.shape[1]}x{diagram.shape[0]} -> {out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Encode every sample, render, and compare. Print a summary table."""
    samples_dir = args.samples
    out_dir = args.outputs
    mem_dir = args.memories
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mem_dir, exist_ok=True)

    rows = []
    for name in sorted(os.listdir(samples_dir)):
        if not name.lower().endswith(".png"):
            continue
        src = os.path.join(samples_dir, name)
        target = load_image_rgb(src)
        mem = encode_image(src)
        mem_path = os.path.join(mem_dir, os.path.splitext(name)[0] + ".json")
        save_memory(mem, mem_path)

        H, W = target.shape[:2]
        recon = render_memory(mem, size=(W, H))
        _save_png(os.path.join(out_dir, os.path.splitext(name)[0] + ".recon.png"), recon)
        diff = cmp_mod.diff_image(target, recon)
        _save_png(os.path.join(out_dir, os.path.splitext(name)[0] + ".diff.png"), diff)

        types = sorted({n.type for n in mem.nodes.values()})
        rows.append({
            "image": name,
            "mse": round(mem.metrics["mse"], 5),
            "psnr": round(mem.metrics["psnr"], 2),
            "complexity": mem.metrics["complexity_total"],
            "nodes": len(mem.nodes),
            "shared": mem.metrics.get("shared_nodes", 0),
            "types": types,
        })

    print(f"{'image':40s} {'mse':>8s} {'psnr':>8s} {'cmpx':>6s} {'nodes':>6s} {'shrd':>5s}  types")
    for r in rows:
        print(f"{r['image']:40s} {r['mse']:>8.4f} {r['psnr']:>8.2f} "
              f"{r['complexity']:>6d} {r['nodes']:>6d} {r['shared']:>5d}  "
              f"{','.join(r['types'])}")
    return 0


def _default_memory_path(image_path: str) -> str:
    base = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join("memories", base + ".json")


# ---------------------------------------------------------------------------
# parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agvm", description="Adaptive Generative Visual Memory")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", help="Encode an image into a saved memory.")
    e.add_argument("image")
    e.add_argument("-o", "--output")
    e.add_argument("--max-depth", type=int, default=3)
    e.add_argument("--max-residuals", type=int, default=1,
                   help="max residual correction layers per region (default 1; 0 disables)")
    e.add_argument("--share", action=argparse.BooleanOptionalAction, default=True,
                   help="opportunistically share repeated sub-DAGs (Phase 3); "
                        "default on. Use --no-share to emit a strict tree.")
    e.set_defaults(func=cmd_encode)

    r = sub.add_parser("render", help="Render an output image from a memory.")
    r.add_argument("memory")
    r.add_argument("-o", "--output")
    r.add_argument("--size", help="WxH (defaults to source size if known)")
    r.add_argument("--layers", action="store_true",
                   help="if root is a composition, render each layer side-by-side")
    r.set_defaults(func=cmd_render)

    er = sub.add_parser("encode-rgbd",
                        help="Phase 4: encode a paired RGB image + depth map "
                             "into a 3D memory (dims=3).")
    er.add_argument("rgb", help="RGB image path")
    er.add_argument("depth", help="depth image path (grayscale; 0=far, 255=near)")
    er.add_argument("-o", "--output")
    er.add_argument("-k", type=int, default=3,
                    help="number of depth clusters / blob_3d nodes (default 3)")
    er.set_defaults(func=cmd_encode_rgbd)

    rr = sub.add_parser("render-rgbd",
                        help="Phase 4: render a 3D memory to RGB + a depth "
                             "pseudocolor PNG.")
    rr.add_argument("memory")
    rr.add_argument("-o", "--output", help="RGB output PNG")
    rr.add_argument("--depth-output", help="depth pseudocolor output PNG")
    rr.add_argument("--size", help="WxH (defaults to source size if known)")
    rr.set_defaults(func=cmd_render_rgbd)

    c = sub.add_parser("compare", help="Compare an image against a memory's reconstruction.")
    c.add_argument("image")
    c.add_argument("memory")
    c.add_argument("-o", "--output", help="optional side-by-side diff PNG")
    c.set_defaults(func=cmd_compare)

    d = sub.add_parser("decay", help="Apply ordered simplifying decay to a memory.")
    d.add_argument("memory")
    d.add_argument("--level", type=int, default=1)
    d.add_argument("-o", "--output")
    d.set_defaults(func=cmd_decay)

    u = sub.add_parser("update", help="Add a higher-level interpretation node.")
    u.add_argument("memory")
    u.add_argument("--node", required=True, help="parent node id to attach to")
    u.add_argument("--concept", required=True)
    u.add_argument("--evidence", default="", help="comma-separated evidence node ids")
    u.add_argument("-o", "--output")
    u.set_defaults(func=cmd_update)

    s = sub.add_parser("summary", help="Inspect a memory.")
    s.add_argument("memory")
    s.set_defaults(func=cmd_summary)

    rc = sub.add_parser("recall", help="List saved memories in a directory.")
    rc.add_argument("--dir", default="memories")
    rc.add_argument("--with-concepts", action="store_true",
                    help="include the list of concepts attached to each memory")
    rc.set_defaults(func=cmd_recall)

    g = sub.add_parser("gallery",
                       help="Render a contact-sheet PNG: target | recon | diff per memory.")
    g.add_argument("--samples", default="sample_images")
    g.add_argument("--memories", default="memories")
    g.add_argument("-o", "--output")
    g.add_argument("--cell", type=int, default=256, help="per-panel pixel size")
    g.set_defaults(func=cmd_gallery)

    insp = sub.add_parser("inspect",
                          help="Render a labeled DAG diagram of a memory.")
    insp.add_argument("memory")
    insp.add_argument("-o", "--output")
    insp.set_defaults(func=cmd_inspect)

    v = sub.add_parser("validate", help="Encode all sample images and report fits.")
    v.add_argument("--samples", default="sample_images")
    v.add_argument("--memories", default="memories")
    v.add_argument("--outputs", default="outputs")
    v.set_defaults(func=cmd_validate)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
