"""Placed shape primitives: ellipse, triangle, rectangle and soft blob.

This module is the single definition of what a shape *covers*. The
renderer and the greedy encoder both call :func:`coverage`, so a shape is
fitted against exactly the pixels it will later draw.

Geometry vectors (relative frame, see :mod:`agvm.frame`):

* ``ellipse``, ``rectangle``, ``gaussian_blob``: ``(cx, cy, rx, ry, theta)``
* ``triangle``: ``(x1, y1, x2, y2, x3, y3)``

An optional ``soft`` in ``[0, 1]`` fades the edge over that share of the
shape's radius (experimental; written only by the forgetting styles).

Edges are anti-aliased over one output pixel. The pixel size is taken from
the sampling grid, never stored, so memories stay resolution independent.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


SHAPE_KINDS = ("ellipse", "triangle", "rectangle", "gaussian_blob")
_BLOB_CUTOFF = 5.0      # sigmas; exp(-12.5) is far below one 8-bit step


def geometry(type_: str, params: Dict[str, Any]) -> np.ndarray:
    """Return the geometry vector for a shape node's ``params``."""
    if type_ == "triangle":
        return np.asarray(params["points"], dtype=np.float64).reshape(6)
    cx, cy = params["center"]
    if type_ == "gaussian_blob":
        rx = params.get("sigma_x", params.get("sigma", 0.2))
        ry = params.get("sigma_y", params.get("sigma", 0.2))
    else:
        rx, ry = params["radii"]
    return np.array([cx, cy, max(float(rx), 1e-6), max(float(ry), 1e-6),
                     float(params.get("rotate", 0.0))], dtype=np.float64)


def make_params(type_: str, geo: np.ndarray, color, alpha: float) -> Dict[str, Any]:
    """Inverse of :func:`geometry`: build JSON-ready, rounded params.

    Three decimals is a quarter pixel at 512 px; small radii keep four.
    """
    g = [round(float(v), 3 if abs(v) >= 0.05 else 4) for v in geo]
    out: Dict[str, Any]
    if type_ == "triangle":
        out = {"points": [g[0:2], g[2:4], g[4:6]]}
    elif type_ == "gaussian_blob":
        out = {"center": g[0:2], "sigma_x": g[2], "sigma_y": g[3]}
        if g[4]:
            out["rotate"] = g[4]
    else:
        out = {"center": g[0:2], "radii": g[2:4]}
        if g[4]:
            out["rotate"] = g[4]
    out["color"] = [round(float(np.clip(c, 0.0, 1.0)), 3) for c in color]
    if alpha < 1.0:
        out["alpha"] = round(float(alpha), 3)
    return out


def pixel_steps(X: np.ndarray, Y: np.ndarray) -> Tuple[float, float, float, float]:
    """Local-frame displacement of one output column and one output row."""
    if X.ndim < 2:
        return 0.0, 0.0, 0.0, 0.0
    cxs = X[0, 1] - X[0, 0] if X.shape[1] > 1 else 0.0
    cys = Y[0, 1] - Y[0, 0] if X.shape[1] > 1 else 0.0
    rxs = X[1, 0] - X[0, 0] if X.shape[0] > 1 else 0.0
    rys = Y[1, 0] - Y[0, 0] if X.shape[0] > 1 else 0.0
    return float(cxs), float(cys), float(rxs), float(rys)


def coverage(type_: str, geo: np.ndarray, X: np.ndarray, Y: np.ndarray,
             steps: Tuple[float, float, float, float]) -> np.ndarray:
    """Coverage in ``[0, 1]`` of one or many shapes.

    ``geo`` has shape ``(..., G)``; ``X``/``Y`` must broadcast against
    ``geo[..., 0]`` (pass ``geo[:, None, :]`` with flat grids for a batch).
    """
    cx_, cy_, rx_, ry_ = steps

    def aa(f, gx, gy):
        # f: implicit function, negative inside; (gx, gy): its gradient.
        g = np.sqrt((gx * cx_ + gy * cy_) ** 2 + (gx * rx_ + gy * ry_) ** 2)
        return np.clip(0.5 - f / np.maximum(g, 1e-9), 0.0, 1.0)

    if type_ == "triangle":
        x1, y1, x2, y2, x3, y3 = (geo[..., i] for i in range(6))
        area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        s = np.where(area >= 0, 1.0, -1.0)
        out = None
        for (ax, ay, bx, by) in ((x1, y1, x2, y2), (x2, y2, x3, y3), (x3, y3, x1, y1)):
            ex, ey = bx - ax, by - ay
            f = -s * (ex * (Y - ay) - ey * (X - ax))
            c = aa(f, s * ey, -s * ex)
            out = c if out is None else np.minimum(out, c)
        return np.where(np.abs(area) < 1e-9, 0.0, out)

    cx, cy, rx, ry, th = (geo[..., i] for i in range(5))
    c, s = np.cos(th), np.sin(th)
    dx, dy = X - cx, Y - cy
    u = (c * dx + s * dy) / rx
    v = (-s * dx + c * dy) / ry
    if type_ == "gaussian_blob":
        d2 = u * u + v * v
        return np.where(d2 > _BLOB_CUTOFF ** 2, 0.0, np.exp(-0.5 * d2))
    if type_ == "ellipse":
        r = np.sqrt(u * u + v * v)
        safe = np.maximum(r, 1e-9)
        gu, gv = u / safe / rx, v / safe / ry
        return aa(r - 1.0, c * gu - s * gv, s * gu + c * gv)
    if type_ == "rectangle":
        a = aa(np.abs(u) - 1.0, c / rx, s / rx)
        b = aa(np.abs(v) - 1.0, -s / ry, c / ry)
        return np.minimum(a, b)
    raise ValueError(f"not a shape type: {type_!r}")


def soft_coverage(type_: str, geo: np.ndarray, soft: float, X: np.ndarray, Y: np.ndarray,
                  steps: Tuple[float, float, float, float]) -> np.ndarray:
    """Coverage of one shape whose edge fades over ``soft`` times its radius.

    The fade is centered on the hard edge, so size and total ink stay about
    the same. It is defined relative to the shape, never in pixels. Where the
    fade is narrower than a pixel this approaches :func:`coverage`.
    """
    if type_ == "gaussian_blob":
        grow = 1.0 + 0.5 * soft * soft
        wide = geo * np.array([1, 1, np.sqrt(grow), np.sqrt(grow), 1])
        return coverage(type_, wide, X, Y, steps) / grow
    pixel = np.sqrt(abs(steps[0] * steps[3] - steps[1] * steps[2]))

    def edge(inside, radius):       # inside: 1 at the center, 0 on the edge, then negative
        q = max(soft, 0.5 * pixel / max(radius, 1e-9))
        t = np.clip(0.5 + inside / (2.0 * q), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    if type_ == "triangle":
        p = geo.reshape(3, 2)
        e = np.roll(p, -1, axis=0) - p
        length = np.hypot(e[:, 0], e[:, 1])
        area = e[0, 0] * -e[2, 1] + e[2, 0] * e[0, 1]
        if abs(area) < 1e-9:
            return np.zeros(np.shape(X))
        inradius = abs(area) / length.sum()
        out = 1.0
        for (ax, ay), (ex, ey), n in zip(p, e, length):
            d = np.sign(area) * (ex * (Y - ay) - ey * (X - ax)) / n
            out = out * edge(d / inradius, inradius)
        return out
    cx, cy, rx, ry, th = geo
    c, s = np.cos(th), np.sin(th)
    dx, dy = X - cx, Y - cy
    u, v = (c * dx + s * dy) / rx, (-s * dx + c * dy) / ry
    if type_ == "ellipse":
        return edge(1.0 - np.sqrt(u * u + v * v), min(rx, ry))
    if type_ == "rectangle":
        return edge(1.0 - np.abs(u), rx) * edge(1.0 - np.abs(v), ry)
    raise ValueError(f"not a shape type: {type_!r}")


def opacity(type_: str, params: Dict[str, Any], X: np.ndarray, Y: np.ndarray,
            steps: Tuple[float, float, float, float]) -> np.ndarray:
    """What a shape node hides at each point: coverage, softness and alpha together."""
    geo, soft = geometry(type_, params), float(params.get("soft", 0.0))
    if soft > 0.0:
        cov = soft_coverage(type_, geo, min(soft, 1.0), X, Y, steps)
    else:
        cov = coverage(type_, geo, X, Y, steps)
    return np.clip(cov * float(params.get("alpha", 1.0)), 0.0, 1.0)


def softened(type_: str, geo: np.ndarray, soft: float) -> np.ndarray:
    """Geometry grown to contain the faded edge, for cropping."""
    if soft <= 0.0:
        return geo
    if type_ == "triangle":         # moving every edge outward scales about the incenter
        p = geo.reshape(3, 2)
        side = np.hypot(*(np.roll(p, -1, axis=0) - np.roll(p, -2, axis=0)).T)
        mid = (side[:, None] * p).sum(0) / max(side.sum(), 1e-12)
        return (mid + (p - mid) * (1.0 + soft)).reshape(6)
    return geo * np.array([1, 1, 1.0 + soft, 1.0 + soft, 1])


def bounds(type_: str, geo: np.ndarray) -> Tuple[float, float, float, float]:
    """Axis-aligned ``(x0, x1, y0, y1)`` containing the shape's support."""
    if type_ == "triangle":
        xs, ys = geo[0::2], geo[1::2]
        return float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    cx, cy, rx, ry, th = geo
    c, s = abs(np.cos(th)), abs(np.sin(th))
    if type_ == "rectangle":
        hx, hy = c * rx + s * ry, s * rx + c * ry
    else:
        k = _BLOB_CUTOFF if type_ == "gaussian_blob" else 1.0
        hx, hy = k * np.hypot(c * rx, s * ry), k * np.hypot(s * rx, c * ry)
    return cx - hx, cx + hx, cy - hy, cy + hy


def crop(type_: str, geo: np.ndarray, X: np.ndarray, Y: np.ndarray
         ) -> Optional[Tuple[slice, slice]]:
    """Row/column slices of an axis-aligned grid that the shape can touch.

    Returns ``None`` when the grid is rotated (no simple crop exists).
    """
    a, b, c, d = pixel_steps(X, Y)
    if b != 0.0 or c != 0.0 or a <= 0.0 or d <= 0.0:
        return None
    x0, x1, y0, y1 = bounds(type_, geo)
    H, W = X.shape
    c0 = int(np.clip(np.floor((x0 - X[0, 0]) / a) - 1, 0, W))
    c1 = int(np.clip(np.ceil((x1 - X[0, 0]) / a) + 2, 0, W))
    r0 = int(np.clip(np.floor((y0 - Y[0, 0]) / d) - 1, 0, H))
    r1 = int(np.clip(np.ceil((y1 - Y[0, 0]) / d) + 2, 0, H))
    return slice(r0, r1), slice(c0, c1)
