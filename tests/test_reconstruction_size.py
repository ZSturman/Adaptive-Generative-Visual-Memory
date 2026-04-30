"""Encoded memory must reconstruct at any output size with the same layout.

Because every saved parameter is in centered relative coordinates, the
same Memory must render at e.g. 64x64 and 256x256 and produce visually
the same image up to resampling. We verify this by downsampling the
larger render and comparing pixel-wise mean error to the smaller one.
"""

import numpy as np
from PIL import Image

from agvm.render import render_memory


def _downsample(arr: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(arr).resize((size, size), Image.BILINEAR), dtype=np.float64
    ) / 255.0


def test_renders_at_multiple_sizes_share_layout(encoded):
    name = "01_horizontal_split_blue_green.png"
    mem = encoded[name]
    a = render_memory(mem, size=(64, 64)).astype(np.float64) / 255.0
    big = render_memory(mem, size=(256, 256))
    b = _downsample(big, 64)
    assert a.shape == b.shape == (64, 64, 3)
    err = np.mean((a - b) ** 2)
    assert err < 0.005, f"layout drifted across sizes: mse={err}"


def test_renders_at_uneven_aspect(encoded):
    """A non-square render must still succeed and be in [0, 255]."""
    name = "03_checkerboard_8x8.png"
    mem = encoded[name]
    img = render_memory(mem, size=(192, 96))
    assert img.shape == (96, 192, 3)
    assert img.dtype == np.uint8


def test_saved_geometry_is_size_independent(encoded):
    """Re-rendering a memory at a tiny size must not modify the memory."""
    name = "05_linear_gradient_left_right.png"
    mem = encoded[name]
    snapshot = mem.to_dict()
    _ = render_memory(mem, size=(32, 32))
    _ = render_memory(mem, size=(512, 256))
    assert mem.to_dict() == snapshot
