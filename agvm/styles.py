"""Experimental: ways a shape can wear out before it is forgotten.

The default style, ``remove``, drops a shape from one strength to the next.
The styles here let it linger. A shape that ``remove`` would have just
dropped has *age* 0; it ages as forgetting goes on and is gone at age 1:

===============  ==========================================================
``soften``       its edge fades over a growing share of its radius
``fade``         it becomes transparent
``desaturate``   its color drains to gray of the same brightness
``simplify``     corners go first (a matching ellipse), then the outline
                 (a soft blob); numbers are kept with fewer digits
``progressive``  all four at once
===============  ==========================================================

``defocus`` works differently. It keeps exactly the shapes ``remove`` would keep,
but blurs all of them, as if the picture went out of focus. The blur grows with
the average distance between the shapes that are left, so it hides about as much
detail as has been lost. Shapes smaller than the blur melt into faint blobs.

Join names with ``+`` to combine some of them, as in ``soften+fade``.
Whether any of this helps is an open question that ``docs/DEGRADATION.md``
tests; nothing here is fitted to people.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Tuple

import numpy as np

from .primitives import BASE_COMPLEXITY
from .shapes import geometry, make_params

OPERATIONS = ("soften", "fade", "desaturate", "simplify")
STYLES = ("remove",) + OPERATIONS + ("progressive", "defocus")
DEFAULT_STYLE = "remove"
DEFAULT_SPREAD = 1.0
DEFOCUS = 0.25          # blur (standard deviation) per unit of added distance between shapes
_LUMA = np.array([0.299, 0.587, 0.114])


def parse_style(style: str) -> FrozenSet[str]:
    """The set of operations a style name stands for (empty for ``remove``)."""
    if style == "remove":
        return frozenset()
    if style == "progressive":
        return frozenset(OPERATIONS)
    names = str(style).split("+")
    if not set(names) <= set(OPERATIONS + ("defocus",)):
        raise ValueError(f"unknown style {style!r}; choose from {', '.join(STYLES)}, "
                         "or join operations with '+'")
    return frozenset(names)


def ages(arrival: np.ndarray, budget: float, spread: float) -> np.ndarray:
    """Age of each shape: 0 while within budget, 1 at ``1 + spread`` times the budget.

    ``arrival`` is the effort at which the forgetting order reaches a shape.
    Budgets only shrink as strength grows, so a shape never gets younger.
    """
    if budget <= 0.0:
        return np.ones(np.shape(arrival))
    return np.clip((arrival / budget - 1.0) / spread, 0.0, 1.0)


def gray(color, amount: float) -> np.ndarray:
    c = np.asarray(color, dtype=np.float64)
    return c + (float(_LUMA @ c) - c) * amount


def matching_ellipse(type_: str, params: Dict[str, Any]) -> np.ndarray:
    """Ellipse with the area, center and spread of a triangle or rectangle."""
    g = geometry(type_, params)
    if type_ == "rectangle":
        k = 2.0 / np.sqrt(np.pi)
        return np.array([g[0], g[1], g[2] * k, g[3] * k, g[4]])
    p = g.reshape(3, 2)
    d = p - p.mean(0)
    values, axes = np.linalg.eigh(d.T @ d / 12.0)           # second moments of a triangle
    r = 2.0 * np.sqrt(np.maximum(values, 1e-10))
    area = 0.5 * abs(np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0]])))
    r = r * np.sqrt(area / max(np.pi * r[0] * r[1], 1e-12))
    return np.array([*p.mean(0), r[1], r[0], np.arctan2(axes[1, 1], axes[0, 1])])


def focus_loss(left: int, total: int, aspect: float) -> Tuple[float, float]:
    """Blur (standard deviation along x and y) once ``left`` of ``total`` shapes remain.

    The frame has area 4, so shapes sit about ``sqrt(4 / n)`` apart. ``aspect``
    is width over height; the blur is round on a picture of that shape.
    """
    s = DEFOCUS * (2.0 / np.sqrt(max(left, 1)) - 2.0 / np.sqrt(max(total, 1)))
    return s / np.sqrt(aspect), s * np.sqrt(aspect)


def defocused(type_: str, params: Dict[str, Any], sigma: Tuple[float, float]
              ) -> Tuple[str, Dict[str, Any], int]:
    """The shape that looks most like this one after a Gaussian blur.

    Variances add under blurring, and total ink is kept, so a shape gets wider
    and fainter. Triangles and rectangles stay what they are until the blur is
    about as wide as they are, then become ellipses.
    """
    alpha, g = float(params.get("alpha", 1.0)), geometry(type_, params)
    s = float(np.sqrt(sigma[0] * sigma[1]))
    if type_ in ("triangle", "rectangle"):
        if type_ == "triangle":
            p = g.reshape(3, 2)
            side = np.hypot(*(np.roll(p, -1, axis=0) - p).T)
            radius = abs(np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0]]))) / max(side.sum(), 1e-9)
        else:
            radius = min(g[2], g[3])
        if s < 0.5 * radius:
            out = dict(params)
            out["soft"] = round(max(2.0 * s / radius, float(params.get("soft", 0.0))), 2)
            return type_, out, BASE_COMPLEXITY[type_]
        type_, g = "ellipse", matching_ellipse(type_, params)
    c, n = np.cos(g[4]), np.sin(g[4])
    turn = np.array([[c, -n], [n, c]])
    blob = type_ == "gaussian_blob"
    own = g[2:4] ** 2 * (1.0 if blob else 0.25)
    values, axes = np.linalg.eigh(turn @ np.diag(own) @ turn.T + np.diag(np.square(sigma)))
    soft = 0.0 if blob else min(1.0, 2.0 * s / np.sqrt(max(g[2] * g[3], 1e-12)))
    # Variance and ink of a disk whose edge fades over ``soft`` of its radius.
    r = np.sqrt(values / (1.0 if blob else 0.25 + 0.226 * soft * soft))
    alpha *= g[2] * g[3] / (r[0] * r[1] * (1.0 + 0.2 * soft * soft))
    wide = np.array([g[0], g[1], r[1], r[0], np.arctan2(axes[1, 1], axes[0, 1])])
    out = make_params(type_, wide, params["color"], min(1.0, alpha))
    if soft > 0.0:
        out["soft"] = round(max(soft, float(params.get("soft", 0.0))), 2)
    return type_, out, BASE_COMPLEXITY[type_]


def worn(type_: str, params: Dict[str, Any], age: float, ops: FrozenSet[str]
         ) -> Tuple[str, Dict[str, Any], int]:
    """``(type, params, complexity)`` of a shape at ``age``; color is left alone."""
    out = dict(params)
    if "simplify" in ops:
        alpha = float(params.get("alpha", 1.0))
        if type_ in ("triangle", "rectangle"):
            type_, out = "ellipse", make_params("ellipse", matching_ellipse(type_, params),
                                                params["color"], alpha)
        if age >= 0.5 and type_ == "ellipse":
            g = geometry(type_, out) * np.array([1, 1, 0.6, 0.6, 1])
            type_, out = "gaussian_blob", make_params("gaussian_blob", g, params["color"], alpha)
        for k, v in out.items():
            if k not in ("color", "alpha"):
                out[k] = [_short(x) for x in v] if isinstance(v, list) else _short(v)
        if "soft" in params:
            out["soft"] = params["soft"]
    if "soften" in ops:
        out["soft"] = round(max(age, float(params.get("soft", 0.0))), 2)
    if "fade" in ops:
        out["alpha"] = round(float(params.get("alpha", 1.0)) * (1.0 - age), 3)
    return type_, out, BASE_COMPLEXITY[type_]


def _short(x: float) -> float:
    return round(float(x), 2 if abs(x) >= 0.05 else 3)
