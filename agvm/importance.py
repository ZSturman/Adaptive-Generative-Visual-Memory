"""Models of which visual information matters most.

Decay deletes the parts of a memory whose loss costs least. "Costs" is
defined here: an :class:`ImportanceModel` turns a change in the picture
into a number. Every model sees only the memory's own full render, never
the source image, because a stored memory no longer has access to it.

=============  ==============================================================
``error``      plain squared error
``contrast``   squared error weighted toward locally high-contrast areas
``structure``  squared error measured on a blur pyramid, so changes that
               survive blurring (layout) cost more than fine texture
``saliency``   squared error weighted by a center-surround saliency map
``combined``   the ``structure`` pyramid with saliency + contrast weights
=============  ==============================================================

``area``, ``recency`` and ``random`` are baselines used by the benchmark:
smallest layer first, last-painted first, and a seeded random order.

These are simple hand-written heuristics, not models fitted to human data.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


IMPORTANCE_MODELS = ("error", "contrast", "structure", "saliency", "combined")
BASELINES = ("area", "recency", "random")

# pyramid block size -> share of the total cost
_PYRAMID = ((1, 0.15), (2, 0.2), (4, 0.3), (8, 0.35))


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge replication; ``sigma`` in pixels."""
    if sigma <= 0:
        return img.astype(np.float64)
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = img.astype(np.float64)
    for axis in (0, 1):
        n = out.shape[axis]
        idx = np.clip(np.arange(n)[:, None] + np.arange(-r, r + 1), 0, n - 1)
        out = np.moveaxis(np.tensordot(np.take(out, idx, axis=axis), k,
                                       axes=([axis + 1], [0])), axis, axis)
    return out


def opponent(rgb: np.ndarray) -> np.ndarray:
    """Luminance, red-green and blue-yellow channels."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.stack([0.299 * r + 0.587 * g + 0.114 * b,
                     0.7 * (r - g), 0.7 * (b - 0.5 * (r + g))], axis=-1)


def contrast_map(rgb: np.ndarray) -> np.ndarray:
    """Local standard deviation in opponent space, scaled to mean 1."""
    o = opponent(rgb)
    s = max(rgb.shape[:2]) / 40.0
    var = np.maximum(blur(o * o, s) - blur(o, s) ** 2, 0.0).sum(-1)
    return _unit_mean(np.sqrt(var))


def saliency_map(rgb: np.ndarray, center_bias: float = 0.3) -> np.ndarray:
    """Multi-scale center-surround differences plus a mild center prior."""
    o = opponent(rgb)
    h, w = rgb.shape[:2]
    side = max(h, w)
    out = np.zeros((h, w))
    for c, s in ((0.015, 0.08), (0.03, 0.16), (0.06, 0.35)):
        d = blur(o, c * side) - blur(o, s * side)
        out += np.sqrt((d * d).sum(-1))
    out += np.sqrt(((blur(o, 0.015 * side) - o.mean(axis=(0, 1))) ** 2).sum(-1))
    y = (np.arange(h) + 0.5) / h * 2 - 1
    x = (np.arange(w) + 0.5) / w * 2 - 1
    prior = np.exp(-(x[None] ** 2 + y[:, None] ** 2) / 0.8)
    return _unit_mean(_unit_mean(out) * (1 - center_bias + center_bias * _unit_mean(prior)))


def _unit_mean(m: np.ndarray) -> np.ndarray:
    mean = float(m.mean())
    return np.ones_like(m) if mean < 1e-9 else m / mean


class ImportanceModel:
    """Cost of a picture change, relative to a fixed reference render."""

    def __init__(self, name: str, reference: np.ndarray):
        if name not in IMPORTANCE_MODELS + BASELINES:
            raise ValueError(f"unknown importance model {name!r}; choose from "
                             f"{', '.join(IMPORTANCE_MODELS + BASELINES)}")
        self.name = name
        h, w = reference.shape[:2]
        if h % 8 or w % 8:
            raise ValueError("reference dimensions must be multiples of 8")
        weight = np.ones((h, w))
        if name == "contrast":
            weight = 0.25 + 0.75 * contrast_map(reference)
        elif name == "saliency":
            weight = 0.25 + 0.75 * saliency_map(reference)
        elif name == "combined":
            weight = (0.3 + 0.45 * saliency_map(reference) + 0.25 * contrast_map(reference))
        scales = _PYRAMID if name in ("structure", "combined") else ((1, 1.0),)
        self.shape = (h, w)
        self.levels = [(f, share, self._pool(weight[..., None], f)[..., 0].astype(np.float32))
                       for f, share in scales]

    @staticmethod
    def _pool(a: np.ndarray, f: int) -> np.ndarray:
        if f == 1:
            return a
        h, w, c = a.shape
        return a.reshape(h // f, f, w // f, f, c).mean(axis=(1, 3))

    def cost(self, delta: np.ndarray) -> float:
        """Cost of a difference image shaped ``(H, W, 3)`` or ``(H*W, 3)``."""
        d = delta.reshape(self.shape + (3,))
        total, at = 0.0, 1
        for f, share, w in self.levels:
            d = self._pool(d, f // at)
            at = f
            total += share * float((w[..., None] * d * d).mean())
        return total


def working_grid(width: float, height: float, long_side: int = 64) -> Tuple[int, int]:
    """A ``(w, h)`` grid near the given aspect with sides divisible by 8."""
    s = long_side / float(max(width, height))
    return (max(16, int(round(width * s / 8)) * 8), max(16, int(round(height * s / 8)) * 8))
