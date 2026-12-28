"""Generative-program primitives.

Each primitive defines:

* ``BASE_COMPLEXITY`` — small integer used by the encoder/decay scoring.
* a ``render(node, memory, X, Y)`` function returning ``(rgb, alpha)``
  where ``rgb`` has shape ``(H, W, 3)`` and ``alpha`` shape ``(H, W)``
  with values in ``[0, 1]``. ``X``/``Y`` are the relative-frame
  coordinate grids (see :mod:`agvm.frame`).

Compositional/structural nodes ("composition", "axis_threshold",
"line_threshold") delegate to other nodes by id. The renderer in
:mod:`agvm.render` walks the graph; primitives never need to know how
they are nested.

Saved geometry never references pixel sizes — every parameter is in
relative units so a memory generated from one image can be re-rendered
at any (W, H).
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from . import shapes


RGB = np.ndarray          # (H, W, 3) float64 in [0, 1]
Alpha = np.ndarray        # (H, W) float64 in [0, 1]
Render = Tuple[RGB, Alpha]
Renderer = Callable[..., Render]


# ---------------------------------------------------------------------------
# helpers


def _full_rgb(color, X: np.ndarray) -> RGB:
    color = np.asarray(color, dtype=np.float64).reshape(3)
    out = np.empty(X.shape + (3,), dtype=np.float64)
    out[..., :] = color
    return np.clip(out, 0.0, 1.0)


def _ones_alpha(X: np.ndarray) -> Alpha:
    return np.ones(X.shape, dtype=np.float64)


def alpha_over(under: Render, over: Render) -> Render:
    """Standard premultiplied alpha-over compositing."""
    ru, au = under
    ro, ao = over
    a = ao + au * (1.0 - ao)
    safe = np.maximum(a, 1e-12)
    rgb = (ro * ao[..., None] + ru * (au * (1.0 - ao))[..., None]) / safe[..., None]
    return rgb, a


# ---------------------------------------------------------------------------
# primitive renderers
# Signature: render_<type>(node, memory, X, Y, render_node) -> (rgb, alpha)
# `render_node` is a callback used by structural primitives so we don't
# import :mod:`agvm.render` and create a circular import.


def render_constant_color(node, memory, X, Y, _render):
    return _full_rgb(node.params["rgb"], X), _ones_alpha(X)


def render_linear_gradient(node, memory, X, Y, _render):
    c0 = np.asarray(node.params["c0"], dtype=np.float64)
    cx = np.asarray(node.params["cx"], dtype=np.float64)
    cy = np.asarray(node.params["cy"], dtype=np.float64)
    rgb = c0 + cx * X[..., None] + cy * Y[..., None]
    return np.clip(rgb, 0.0, 1.0), _ones_alpha(X)


def render_radial_gradient(node, memory, X, Y, _render):
    cx, cy = node.params["center"]
    sigma = max(float(node.params["sigma"]), 1e-6)
    c_center = np.asarray(node.params["color_center"], dtype=np.float64)
    c_far = np.asarray(node.params["color_far"], dtype=np.float64)
    d2 = (X - cx) ** 2 + (Y - cy) ** 2
    w = np.exp(-d2 / (2.0 * sigma * sigma))
    rgb = c_far + (c_center - c_far) * w[..., None]
    return np.clip(rgb, 0.0, 1.0), _ones_alpha(X)


def _pixel(nx: float, ny: float, X, Y) -> float:
    """Size of one output pixel measured along the direction (nx, ny)."""
    cx, cy, rx, ry = shapes.pixel_steps(X, Y)
    return max(float(np.hypot(nx * cx + ny * cy, nx * rx + ny * ry)), 1e-9)


def _split(node, proj, cut, pixel, X, Y, _render):
    """Blend child 0 (``proj >= cut``) with child 1 across one pixel."""
    m = np.clip(0.5 + (proj - cut) / pixel, 0.0, 1.0)
    pos_rgb, pos_a = _render(node.children[0], X, Y)
    neg_rgb, neg_a = _render(node.children[1], X, Y)
    pa, na = m * pos_a, (1.0 - m) * neg_a
    a = pa + na
    rgb = (pos_rgb * pa[..., None] + neg_rgb * na[..., None]) / np.maximum(a, 1e-12)[..., None]
    return rgb, a


def _even_band(phase: np.ndarray, pixel: float) -> np.ndarray:
    """Anti-aliased indicator of ``floor(phase)`` being even."""
    frac = phase - np.floor(phase)
    edge = np.minimum(frac, 1.0 - frac) / max(pixel, 1e-9)
    inside = np.clip(0.5 + edge, 0.0, 1.0)
    return np.where(np.floor(phase).astype(np.int64) & 1, 1.0 - inside, inside)


def render_axis_threshold(node, memory, X, Y, _render):
    on_x = node.params["axis"] == "x"
    pixel = _pixel(1.0, 0.0, X, Y) if on_x else _pixel(0.0, 1.0, X, Y)
    return _split(node, X if on_x else Y, float(node.params["t"]), pixel, X, Y, _render)


def render_line_threshold(node, memory, X, Y, _render):
    nx, ny = float(node.params["nx"]), float(node.params["ny"])
    return _split(node, nx * X + ny * Y, float(node.params["c"]),
                  _pixel(nx, ny, X, Y), X, Y, _render)


def _two_color(node, even, X):
    a = np.asarray(node.params["color_a"], dtype=np.float64)
    b = np.asarray(node.params["color_b"], dtype=np.float64)
    return np.clip(b + (a - b) * even[..., None], 0.0, 1.0), _ones_alpha(X)


def render_checkerboard(node, memory, X, Y, _render):
    p = node.params
    fx, fy = float(p["fx"]), float(p["fy"])
    ex = _even_band(fx * X + float(p.get("phase_x", 0.0)), fx * _pixel(1, 0, X, Y))
    ey = _even_band(fy * Y + float(p.get("phase_y", 0.0)), fy * _pixel(0, 1, X, Y))
    return _two_color(node, ex * ey + (1 - ex) * (1 - ey), X)


def render_square_wave(node, memory, X, Y, _render):
    f = float(node.params["frequency"])
    on_x = node.params["axis"] == "x"
    pixel = _pixel(1, 0, X, Y) if on_x else _pixel(0, 1, X, Y)
    even = _even_band(f * (X if on_x else Y) + float(node.params.get("phase", 0.0)), f * pixel)
    return _two_color(node, even, X)


def render_dot_grid(node, memory, X, Y, _render):
    sx, sy = node.params["spacing"]
    ox, oy = node.params.get("offset", (0.0, 0.0))
    sigma = max(float(node.params["sigma"]), 1e-6)
    c_dot = np.asarray(node.params["color_dot"], dtype=np.float64)
    c_bg = np.asarray(node.params["color_bg"], dtype=np.float64)
    # distance to the nearest grid lattice point in relative coords
    rx = ((X - ox) / sx + 0.5) % 1.0 - 0.5
    ry = ((Y - oy) / sy + 0.5) % 1.0 - 0.5
    dx = rx * sx
    dy = ry * sy
    w = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
    rgb = c_bg + (c_dot - c_bg) * w[..., None]
    return np.clip(rgb, 0.0, 1.0), _ones_alpha(X)


def _shape_alpha(node, X, Y) -> Alpha:
    geo = shapes.geometry(node.type, node.params)
    cov = shapes.coverage(node.type, geo, X, Y, shapes.pixel_steps(X, Y))
    return np.clip(cov * float(node.params.get("alpha", 1.0)), 0.0, 1.0)


def render_shape(node, memory, X, Y, _render):
    """Ellipse, triangle, rectangle or soft (optionally rotated) blob."""
    return _full_rgb(node.params["color"], X), _shape_alpha(node, X, Y)


render_gaussian_blob = render_shape


def render_gaussian_blob_3d(node, memory, X, Y, _render):
    """Phase 4: a depth-bearing 3D Gaussian blob.

    Params: ``center=[cx, cy, cz]``, ``sigma_x``, ``sigma_y``,
    ``sigma_z``, ``color=[r, g, b]``.

    The 2D rendering footprint is the ``(sigma_x, sigma_y)`` Gaussian
    centered at ``(cx, cy)``. The depth ``cz`` and ``sigma_z`` are
    consumed by the 3D-aware compositor (:func:`agvm.render.render_rgbd`)
    to determine occlusion ordering and the per-pixel depth buffer; in
    a flat 2D context they have no effect on the alpha-over output.
    """
    cx, cy, _cz = node.params["center"]
    sx = max(float(node.params.get("sigma_x", 0.2)), 1e-6)
    sy = max(float(node.params.get("sigma_y", 0.2)), 1e-6)
    color = _full_rgb(node.params["color"], X)
    dx = (X - cx) / sx
    dy = (Y - cy) / sy
    w = np.exp(-0.5 * (dx * dx + dy * dy))
    return color, np.clip(w, 0.0, 1.0)


def bilinear_upsample(values: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Sample a small (h, w, 3) grid at relative coords (X, Y)∈[-1,1]."""
    vh, vw = values.shape[:2]
    # map [-1, 1] to [0, vw-1] / [0, vh-1]
    u = (X + 1.0) * 0.5 * (vw - 1)
    v = (Y + 1.0) * 0.5 * (vh - 1)
    u = np.clip(u, 0, vw - 1)
    v = np.clip(v, 0, vh - 1)
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    u1 = np.clip(u0 + 1, 0, vw - 1)
    v1 = np.clip(v0 + 1, 0, vh - 1)
    fu = (u - u0)[..., None]
    fv = (v - v0)[..., None]
    c00 = values[v0, u0]
    c10 = values[v0, u1]
    c01 = values[v1, u0]
    c11 = values[v1, u1]
    top = c00 * (1 - fu) + c10 * fu
    bot = c01 * (1 - fu) + c11 * fu
    return top * (1 - fv) + bot * fv


def render_low_freq_field(node, memory, X, Y, _render):
    values = np.asarray(node.params["values"], dtype=np.float64)
    rgb = bilinear_upsample(values, X, Y)
    return np.clip(rgb, 0.0, 1.0), _ones_alpha(X)


def render_residual_field(node, memory, X, Y, _render):
    """A small color grid blended over the layers below with weight ``alpha``.

    The built-in encoder does not emit this type; it remains so existing
    hand-built memories keep rendering.
    """
    values = np.asarray(node.params["values"], dtype=np.float64)
    a = float(node.params.get("alpha", 1.0))
    rgb = bilinear_upsample(values, X, Y)
    return np.clip(rgb, 0.0, 1.0), np.full(X.shape, a, dtype=np.float64)


def render_composition(node, memory, X, Y, _render):
    """Alpha-over composite of children in order (first = bottom)."""
    rgb = np.zeros(X.shape + (3,), dtype=np.float64)
    a = np.zeros(X.shape, dtype=np.float64)
    for child_id in node.children:
        child = memory.nodes.get(child_id)
        window = None
        if child is not None and child.type in shapes.SHAPE_KINDS and not child.frame_transform:
            # Only touch the pixels a shape can reach.
            window = shapes.crop(child.type, shapes.geometry(child.type, child.params), X, Y)
        if window is None:
            rgb, a = alpha_over((rgb, a), _render(child_id, X, Y))
            continue
        Xw = X[window]
        if Xw.size == 0:
            continue
        geo = shapes.geometry(child.type, child.params)
        ca = shapes.coverage(child.type, geo, Xw, Y[window], shapes.pixel_steps(X, Y))
        ca = np.clip(ca * float(child.params.get("alpha", 1.0)), 0.0, 1.0)
        rgb[window], a[window] = alpha_over(
            (rgb[window], a[window]), (_full_rgb(child.params["color"], Xw), ca))
    return rgb, a


def render_interpretation(node, memory, X, Y, _render):
    """Interpretation nodes do not render visual content themselves.

    They are metadata that point at evidence nodes. Rendering returns a
    fully transparent layer so they are inert when accidentally placed
    in the render path.
    """
    return (
        np.zeros(X.shape + (3,), dtype=np.float64),
        np.zeros(X.shape, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# registry

REGISTRY: Dict[str, Renderer] = {
    "constant_color":   render_constant_color,
    "linear_gradient":  render_linear_gradient,
    "radial_gradient":  render_radial_gradient,
    "axis_threshold":   render_axis_threshold,
    "line_threshold":   render_line_threshold,
    "checkerboard":     render_checkerboard,
    "square_wave":      render_square_wave,
    "dot_grid":         render_dot_grid,
    "gaussian_blob":    render_shape,
    "ellipse":          render_shape,
    "triangle":         render_shape,
    "rectangle":        render_shape,
    "gaussian_blob_3d": render_gaussian_blob_3d,
    "low_freq_field":   render_low_freq_field,
    "residual_field":   render_residual_field,
    "composition":      render_composition,
    "interpretation":   render_interpretation,
}


# Approximate description-length cost per primitive. Used by the encoder
# to prefer simpler programs (MDL-style) and by decay to simplify in
# order of cost.
BASE_COMPLEXITY: Dict[str, int] = {
    "constant_color":  1,
    "linear_gradient": 4,
    "radial_gradient": 6,
    "axis_threshold":  2,
    "line_threshold":  3,
    "checkerboard":    5,
    "square_wave":     4,
    "dot_grid":        7,
    "gaussian_blob":   5,
    "ellipse":         6,
    "triangle":        7,
    "rectangle":       6,
    "gaussian_blob_3d": 7,
    "low_freq_field":  16,   # adjusted at encode time for grid size
    "residual_field":  20,
    "composition":     1,
    "interpretation":  1,
}


def known_types() -> Tuple[str, ...]:
    return tuple(REGISTRY.keys())
