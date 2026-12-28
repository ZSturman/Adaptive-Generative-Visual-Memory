"""Experimental: encode a synthetic color + depth scene and render it back.

Writes outputs/rgbd.{png,depth.png,json,recon.png,recon.depth.png}.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from agvm import encode_rgbd, save_memory
from agvm.cli import main as main_cli
from agvm.frame import build_grid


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
    os.makedirs("outputs", exist_ok=True)
    rgb, depth = synth_scene(192)
    Image.fromarray(rgb).save("outputs/rgbd.png")
    Image.fromarray(depth).save("outputs/rgbd.depth.png")
    save_memory(encode_rgbd("outputs/rgbd.png", "outputs/rgbd.depth.png", k=4), "outputs/rgbd.json")
    main_cli(["render-rgbd", "outputs/rgbd.json", "-o", "outputs/rgbd.recon.png",
              "--depth-output", "outputs/rgbd.recon.depth.png"])


if __name__ == "__main__":
    main()
