"""Render a Memory back to an image at any output size."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .frame import FrameTransform, build_grid
from .memory import Memory
from .primitives import REGISTRY, alpha_over


def render_node(memory: Memory, node_id: str, X: np.ndarray, Y: np.ndarray):
    node = memory.get(node_id)
    ft = FrameTransform.from_dict(node.frame_transform)
    if ft is not None:
        Xl, Yl = ft.to_local(X, Y)
    else:
        Xl, Yl = X, Y
    fn = REGISTRY.get(node.type)
    if fn is None:
        raise ValueError(f"unknown node type: {node.type!r}")

    def _child(child_id, Xc, Yc):
        return render_node(memory, child_id, Xc, Yc)

    return fn(node, memory, Xl, Yl, _child)


def render_memory(memory: Memory, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """Render the memory's root node to an RGB image of shape (H, W, 3).

    ``size`` is ``(width, height)``. Returned dtype is uint8.

    For 3D memories (``memory.dims == 3``) this delegates to
    :func:`render_rgbd` and discards the depth buffer.
    """
    if getattr(memory, "dims", 2) == 3:
        rgb, _ = render_rgbd(memory, size)
        return rgb
    width, height = size
    X, Y = build_grid(width, height)
    rgb, _ = render_node(memory, memory.root_id, X, Y)
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# Phase 4: 3D-aware rendering with a depth buffer.


def _collect_3d_leaves(
    memory: Memory,
    node_id: str,
    z_offset: float = 0.0,
) -> list:
    """Walk the DAG and return a list of ``(node_id, effective_z,
    inherited_ft_chain)`` for every depth-bearing leaf.

    ``effective_z`` is the leaf's ``params["center"][2]`` plus the sum of
    ``translate_z`` along its ancestor chain. 2D primitives are returned
    with ``effective_z = z_offset`` so they paint at their inherited
    depth (which defaults to 0 for an un-transformed root).
    """
    node = memory.get(node_id)
    ft = FrameTransform.from_dict(node.frame_transform)
    z_here = z_offset + (ft.translate_z if ft is not None else 0.0)
    leaves: list = []
    if node.type == "composition":
        for cid in node.children:
            leaves.extend(_collect_3d_leaves(memory, cid, z_here))
        return leaves
    # Treat every other node type as a leaf for compositing purposes.
    if node.type == "gaussian_blob_3d":
        cz = float(node.params["center"][2])
        eff_z = z_here + cz
    else:
        eff_z = z_here
    leaves.append((node_id, eff_z))
    return leaves


def render_rgbd(
    memory: Memory,
    size: Tuple[int, int] = (256, 256),
    *,
    bg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    alpha_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a 3D memory to ``(rgb_uint8, depth_float)``.

    Algorithm: collect every leaf primitive together with its effective
    depth ``z`` (own z + ancestor ``translate_z``), sort back-to-front
    (smallest z first; ``z=+1`` is closest to viewer), and alpha-over
    each leaf's RGBA contribution. The returned depth buffer records,
    at every pixel, the ``z`` of the most-recently-applied contributor
    whose alpha at that pixel exceeded ``alpha_threshold`` (NaN where no
    contributor met the threshold).

    2D primitives embedded in a 3D memory are supported — they paint at
    their inherited depth (root = 0 unless an ancestor provides
    ``translate_z``), making it natural to drop a flat background plane
    behind a stack of foreground blobs.
    """
    width, height = size
    X, Y = build_grid(width, height)
    leaves = _collect_3d_leaves(memory, memory.root_id, 0.0)
    # Stable sort so ties in z preserve declaration order (parent's
    # children list is already a deterministic order).
    leaves.sort(key=lambda t: t[1])
    out_rgb = np.broadcast_to(
        np.array(bg, dtype=np.float64).reshape(1, 1, 3),
        (height, width, 3),
    ).copy()
    out_a = np.zeros((height, width), dtype=np.float64)
    depth = np.full((height, width), np.nan, dtype=np.float64)
    for node_id, z in leaves:
        rgb, a = render_node(memory, node_id, X, Y)
        # Per-leaf composite (not a tree), so we paint directly onto the
        # accumulator with alpha-over.
        a3 = a[..., None]
        out_rgb = rgb * a3 + out_rgb * (1.0 - a3)
        out_a = a + out_a * (1.0 - a)
        # Update depth buffer where this leaf is sufficiently opaque.
        mask = a >= alpha_threshold
        depth = np.where(mask, z, depth)
    rgb_u8 = (np.clip(out_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return rgb_u8, depth


def render_layers(
    memory: Memory,
    size: Tuple[int, int] = (256, 256),
    *,
    separator: int = 4,
    bg: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Render each child of a root ``composition`` separately, plus the
    cumulative composite, side-by-side.

    If the root is not a composition the result is a single panel
    (the regular render). Each per-layer panel is alpha-composited onto
    a flat ``bg`` color so transparency is visible.
    """
    width, height = size
    X, Y = build_grid(width, height)
    root = memory.nodes[memory.root_id]
    bg_arr = np.array(bg, dtype=np.float64).reshape(1, 1, 3)
    bg_arr = np.broadcast_to(bg_arr, (height, width, 3)).copy()

    if root.type != "composition" or not root.children:
        rgb, _ = render_node(memory, memory.root_id, X, Y)
        return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    panels = []
    cum_rgb = np.zeros((height, width, 3), dtype=np.float64)
    cum_a = np.zeros((height, width), dtype=np.float64)
    for child_id in root.children:
        rgb, a = render_node(memory, child_id, X, Y)
        layer_vis = rgb * a[..., None] + bg_arr * (1.0 - a[..., None])
        panels.append(np.clip(layer_vis, 0.0, 1.0))
        cum_rgb, cum_a = alpha_over((cum_rgb, cum_a), (rgb, a))
    cum_vis = cum_rgb * cum_a[..., None] + bg_arr * (1.0 - cum_a[..., None])
    panels.append(np.clip(cum_vis, 0.0, 1.0))

    sep = np.ones((height, separator, 3), dtype=np.float64)
    out_chunks = []
    for i, p in enumerate(panels):
        if i > 0:
            out_chunks.append(sep)
        out_chunks.append(p)
    sheet = np.concatenate(out_chunks, axis=1)
    return (np.clip(sheet, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
