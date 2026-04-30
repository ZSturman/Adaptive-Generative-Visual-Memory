"""Relative coordinate frames.

Convention (documented and used everywhere in this package):

* The center of the image is the origin (0, 0).
* x ranges over [-1, 1] from left to right.
* y ranges over [-1, 1] from top to bottom (y INCREASES DOWNWARD).
  This matches image-array scan order (row 0 at the top) and avoids
  having to flip the y-axis at every conversion boundary.
* All saved geometry is expressed in these units. Saved memories never
  contain pixel widths/heights; reconstruction picks any output size.
* A node may carry an optional ``frame_transform`` that maps a local
  child frame into its parent frame. Phase-1 supports translation and
  per-axis scale; rotation is reserved in the schema for future use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def build_grid(width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return X, Y grids of shape (H, W) in centered relative coords.

    Pixel centers are sampled. The leftmost column has x ~ -1 + 1/W and
    the rightmost ~ 1 - 1/W (likewise for y). Endpoints are at the image
    edges so a 2x2 grid still spans roughly [-1, 1].
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    xs = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    ys = (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0 - 1.0
    X, Y = np.meshgrid(xs, ys)
    return X, Y


@dataclass(frozen=True)
class FrameTransform:
    """Affine map from a local child frame into a parent frame.

    A point ``p_local`` is placed in the parent at::

        p_parent = translate + scale * R(rotate) @ p_local

    For Phase-1 the encoder only emits identity transforms, but the
    schema and renderer support transforms so nested local structures
    (e.g. a reusable shape placed at multiple scene locations) compose
    cleanly later.

    Phase 4 adds optional ``translate_z`` / ``scale_z`` for 3D memories.
    They default to identity (0.0 / 1.0) and are only emitted in
    ``to_dict`` when non-default, so 2D round-trips stay byte-clean.
    """

    translate: Tuple[float, float] = (0.0, 0.0)
    scale: Tuple[float, float] = (1.0, 1.0)
    rotate: float = 0.0  # radians; reserved
    translate_z: float = 0.0
    scale_z: float = 1.0

    def to_local(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse-map parent-frame samples into the local frame."""
        tx, ty = self.translate
        sx, sy = self.scale
        Xp = X - tx
        Yp = Y - ty
        if self.rotate:
            c, s = np.cos(-self.rotate), np.sin(-self.rotate)
            Xr = c * Xp - s * Yp
            Yr = s * Xp + c * Yp
        else:
            Xr, Yr = Xp, Yp
        if sx == 0 or sy == 0:
            raise ValueError("frame scale must be nonzero")
        return Xr / sx, Yr / sy

    def to_local_z(self, z: float) -> float:
        """Inverse-map a z value from parent into local frame."""
        if self.scale_z == 0:
            raise ValueError("frame scale_z must be nonzero")
        return (z - self.translate_z) / self.scale_z

    def to_dict(self) -> dict:
        d = {
            "translate": list(self.translate),
            "scale": list(self.scale),
            "rotate": self.rotate,
        }
        # Keep 2D transforms byte-identical to the v1 representation.
        if self.translate_z != 0.0:
            d["translate_z"] = self.translate_z
        if self.scale_z != 1.0:
            d["scale_z"] = self.scale_z
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["FrameTransform"]:
        if d is None:
            return None
        return cls(
            translate=tuple(d.get("translate", (0.0, 0.0))),
            scale=tuple(d.get("scale", (1.0, 1.0))),
            rotate=float(d.get("rotate", 0.0)),
            translate_z=float(d.get("translate_z", 0.0)),
            scale_z=float(d.get("scale_z", 1.0)),
        )


def is_identity(ft: Optional[FrameTransform]) -> bool:
    if ft is None:
        return True
    return (
        ft.translate == (0.0, 0.0)
        and ft.scale == (1.0, 1.0)
        and ft.rotate == 0.0
        and ft.translate_z == 0.0
        and ft.scale_z == 1.0
    )
