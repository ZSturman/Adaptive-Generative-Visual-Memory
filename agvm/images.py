"""Reading pictures into plain RGB arrays."""

from __future__ import annotations

import os
from typing import Tuple, Union

import numpy as np
from PIL import Image, ImageOps


ImageLike = Union[str, "os.PathLike[str]", np.ndarray, Image.Image]


def load_image_rgb(image: ImageLike, background: Tuple[int, int, int] = (255, 255, 255)
                   ) -> np.ndarray:
    """Return an ``(H, W, 3)`` uint8 array from a path, PIL image or array.

    EXIF rotation is applied, transparency is flattened onto ``background``,
    and 16-bit grayscale is rescaled. Float arrays must be in ``[0, 1]``.
    """
    if isinstance(image, np.ndarray):
        return _array_to_rgb(image, background)
    if isinstance(image, Image.Image):
        return _pil_to_rgb(image, background)
    with Image.open(image) as img:
        return _pil_to_rgb(img, background)


def _pil_to_rgb(img: Image.Image, background) -> np.ndarray:
    img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I") or img.mode == "F":
        a = np.asarray(img, dtype=np.float64)
        top = 65535.0 if a.max() > 255 else 255.0 if a.max() > 1 else 1.0
        return _array_to_rgb(np.clip(a / top, 0, 1), background)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        return _array_to_rgb(np.asarray(img.convert("RGBA")), background)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _array_to_rgb(a: np.ndarray, background) -> np.ndarray:
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4) or 0 in a.shape:
        raise ValueError(f"expected an image shaped (H, W), (H, W, 3) or (H, W, 4); got {a.shape}")
    if a.dtype == np.uint8 and a.shape[2] == 3:
        return a
    if a.dtype.kind in "ui":
        f = a.astype(np.float64) / np.iinfo(a.dtype).max
    elif a.dtype.kind == "b":
        f = a.astype(np.float64)
    else:
        f = a.astype(np.float64)
        if not np.isfinite(f).all() or f.min() < -1e-6 or f.max() > 1 + 1e-6:
            raise ValueError("float images must contain finite values in [0, 1]")
    if a.shape[2] in (2, 4):
        alpha = f[..., -1:]
        f = f[..., :-1] * alpha + np.asarray(background, dtype=np.float64) / 255.0 * (1 - alpha)
    if f.shape[2] == 1:
        f = np.repeat(f, 3, axis=2)
    return (np.clip(f, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def resize_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Area-average down (or bilinear up); returns floats in ``[0, 1]``."""
    h, w = rgb.shape[:2]
    if (w, h) != (width, height):
        method = Image.BOX if width <= w and height <= h else Image.BILINEAR
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height), method))
    return rgb.astype(np.float64) / 255.0
