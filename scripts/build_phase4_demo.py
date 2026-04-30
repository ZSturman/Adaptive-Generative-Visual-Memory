"""Phase 4 demo: build a synthetic RGB-D scene, encode it via
``encode_rgbd``, then render the resulting 3D memory through
``render_rgbd`` and save its inspect diagram.

Outputs (all under ``outputs/`` so the synthetic inputs do not
collide with the curated ``sample_images/`` test fixtures):

* outputs/demo_rgbd.input.png       — synthetic RGB
* outputs/demo_rgbd.input.depth.png — synthetic depth (8-bit grayscale)
* memories/demo_rgbd.json           — encoded 3D memory
* outputs/demo_rgbd.recon.png       — re-rendered RGB
* outputs/demo_rgbd.depth.png       — re-rendered depth pseudocolor
* outputs/demo_rgbd.dag.png         — DAG diagram
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from agvm.encoder import encode_rgbd
from agvm.frame import build_grid
from agvm.inspect import render_dag_diagram
from agvm.io import save_memory
from agvm.render import render_rgbd


def _depth_pseudocolor(depth: np.ndarray) -> np.ndarray:
    """Same ramp the CLI uses, kept inline so the script has no
    cross-cutting dependency."""
    h, w = depth.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = ~np.isnan(depth)
    if not valid.any():
        return out
    z = np.clip((depth[valid] + 1.0) * 0.5, 0.0, 1.0)
    r = np.clip(2.0 * z - 0.5, 0, 1)
    g = np.clip(z, 0, 1)
    b = np.clip(1.0 - 1.5 * z, 0, 1)
    out[valid, 0] = (r * 255).astype(np.uint8)
    out[valid, 1] = (g * 255).astype(np.uint8)
    out[valid, 2] = (b * 255).astype(np.uint8)
    return out


def synth_scene(size: int = 192):
    """Three softly fading colored disks at three distinct depths.

    Painter's order: deeper disks paint first, near disks paint over.
    """
    X, Y = build_grid(size, size)
    rgb = np.full((size, size, 3), 0.08, dtype=np.float64)
    depth = np.full((size, size), -0.95, dtype=np.float64)
    disks = [
        # cx,    cy,    radius, color,            z
        (-0.45, -0.35, 0.32, [0.92, 0.30, 0.22], -0.40),
        (0.45, -0.20, 0.28, [0.25, 0.85, 0.35], 0.00),
        (0.05, 0.40, 0.40, [0.20, 0.40, 0.95], 0.55),
    ]
    for cx, cy, r, color, z in sorted(disks, key=lambda d: d[4]):
        d2 = (X - cx) ** 2 + (Y - cy) ** 2
        m = d2 <= (r * r)
        rgb[m] = np.array(color)
        depth[m] = z
    rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    depth_u8 = (((depth + 1.0) * 0.5).clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return rgb_u8, depth_u8


def main() -> None:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    memories_dir = os.path.join(here, "memories")
    outputs_dir = os.path.join(here, "outputs")
    for d in (memories_dir, outputs_dir):
        os.makedirs(d, exist_ok=True)

    rgb_u8, depth_u8 = synth_scene(192)
    rgb_path = os.path.join(outputs_dir, "demo_rgbd.input.png")
    depth_path = os.path.join(outputs_dir, "demo_rgbd.input.depth.png")
    Image.fromarray(rgb_u8).save(rgb_path)
    Image.fromarray(depth_u8, mode="L").save(depth_path)

    mem = encode_rgbd(rgb_path, depth_path, k=4)
    mem_path = os.path.join(memories_dir, "demo_rgbd.json")
    save_memory(mem, mem_path)

    rgb_out, depth_out = render_rgbd(mem, size=(192, 192))
    Image.fromarray(rgb_out).save(os.path.join(outputs_dir, "demo_rgbd.recon.png"))
    Image.fromarray(_depth_pseudocolor(depth_out)).save(
        os.path.join(outputs_dir, "demo_rgbd.depth.png")
    )

    diagram = render_dag_diagram(mem)
    Image.fromarray(np.asarray(diagram, dtype=np.uint8)).save(
        os.path.join(outputs_dir, "demo_rgbd.dag.png")
    )

    dm = mem.metrics.get("depth_mse", float("nan"))
    print(f"saved {rgb_path}")
    print(f"saved {depth_path}")
    print(f"saved {mem_path}")
    print(f"  dims={mem.dims}  k={mem.metrics.get('k_clusters')}  "
          f"complexity={mem.metrics['complexity_total']}  "
          f"mse={mem.metrics['mse']:.4f}  depth_mse={dm:.4f}")


if __name__ == "__main__":
    main()
