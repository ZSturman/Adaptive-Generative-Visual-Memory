"""Image comparison metrics used by the validate/test paths."""

from __future__ import annotations

from typing import Dict

import numpy as np


def _to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float64) / 255.0
    return img.astype(np.float64)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    a = _to_float(a)
    b = _to_float(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    err = mse(a, b)
    if err <= 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / err))


def ssim_lite(a: np.ndarray, b: np.ndarray, window: int = 7) -> float:
    """A simple, dependency-free SSIM approximation (luminance only).

    This is not full SSIM; it's a coarse mean/variance similarity that
    we use as a sanity check, not a publication-grade metric.
    """
    a = _to_float(a).mean(axis=-1) if a.ndim == 3 else _to_float(a)
    b = _to_float(b).mean(axis=-1) if b.ndim == 3 else _to_float(b)
    mu_a = a.mean()
    mu_b = b.mean()
    var_a = a.var()
    var_b = b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(num / den)


def compare_images(target: np.ndarray, reconstruction: np.ndarray) -> Dict[str, float]:
    return {
        "mse": mse(target, reconstruction),
        "psnr": psnr(target, reconstruction),
        "ssim_lite": ssim_lite(target, reconstruction),
    }


def diff_image(target: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    """Side-by-side: [target | reconstruction | abs-diff*4 clipped]."""
    a = _to_float(target)
    b = _to_float(reconstruction)
    if a.shape != b.shape:
        # resize reconstruction by simple nearest to target shape
        from PIL import Image  # local to keep core import light
        pil = Image.fromarray((b * 255).astype(np.uint8))
        pil = pil.resize((a.shape[1], a.shape[0]))
        b = np.asarray(pil, dtype=np.float64) / 255.0
    diff = np.clip(np.abs(a - b) * 4.0, 0.0, 1.0)
    out = np.concatenate([a, b, diff], axis=1)
    return (out * 255 + 0.5).astype(np.uint8)
