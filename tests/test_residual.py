"""Phase 2: residual gaussian_blob layering on top of a base primitive."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agvm.encoder import encode_image
from agvm.frame import build_grid
from agvm.render import render_memory, render_layers

SAMPLES = Path(__file__).resolve().parent.parent / "agvm" / "sample_images"


def _synth_gradient_plus_blob(size: int = 96) -> np.ndarray:
    """Build a target = checkerboard base + localized Gaussian blob.

    A checkerboard fits via the dedicated ``checkerboard`` primitive but
    the smooth Gaussian bump cannot be expressed by any single primitive
    in the library, so accepting a residual ``gaussian_blob`` layer is
    strictly the cheapest explanation.
    """
    X, Y = build_grid(size, size)
    # 4x4 checkerboard, low contrast so the blob dominates locally
    cb = ((np.floor((X + 1.0) * 2.0).astype(int)
           + np.floor((Y + 1.0) * 2.0).astype(int)) % 2).astype(np.float64)
    base = np.stack([0.3 + 0.2 * cb, 0.3 + 0.2 * cb, 0.4 + 0.2 * cb], axis=-1)
    cx, cy = 0.3, -0.2
    sigma = 0.15
    g = np.exp(-(((X - cx) ** 2) + ((Y - cy) ** 2)) / (2.0 * sigma * sigma))
    blob = np.stack([g, g * 0.4, g * 0.4], axis=-1) * 0.6
    img = np.clip(base + blob, 0.0, 1.0)
    return (img * 255.0 + 0.5).astype(np.uint8)


def test_residual_layer_attaches_blob():
    """With residuals enabled, encoder should compose linear_gradient + gaussian_blob."""
    img = _synth_gradient_plus_blob()
    mem = encode_image(img, max_residual_layers=1, mode="structure")

    types = sorted({n.type for n in mem.nodes.values()})
    assert "composition" in types, f"expected composition root, got {types}"
    assert "gaussian_blob" in types, f"expected gaussian_blob residual, got {types}"

    root = mem.nodes[mem.root_id]
    assert root.type == "composition"
    child_types = [mem.nodes[c].type for c in root.children]
    # Base primitive should be a smooth fit; blob is the residual layer.
    assert "gaussian_blob" in child_types
    assert any(t in {"checkerboard", "linear_gradient", "radial_gradient",
                     "low_freq_field", "constant_color", "square_wave"}
               for t in child_types)

    # Reconstruction must be reasonable.
    assert mem.metrics["mse"] < 0.01


def test_residual_disabled_emits_no_composition():
    img = _synth_gradient_plus_blob()
    mem = encode_image(img, max_residual_layers=0, mode="structure")
    types = {n.type for n in mem.nodes.values()}
    assert "composition" not in types
    assert "gaussian_blob" not in types


def test_clean_sample_does_not_get_residual():
    """A pure checkerboard should not gain a redundant residual layer."""
    from PIL import Image

    img = np.array(Image.open(SAMPLES / "03_checkerboard_8x8.png").convert("RGB"))
    mem = encode_image(img, max_residual_layers=1, mode="structure")
    types = {n.type for n in mem.nodes.values()}
    assert "gaussian_blob" not in types
    assert "composition" not in types


def test_render_layers_shape_for_composition():
    """render_layers should produce a wider sheet than the single render
    when the root is a composition (panels: layers + composite)."""
    img = _synth_gradient_plus_blob()
    mem = encode_image(img, max_residual_layers=1, mode="structure")
    if mem.nodes[mem.root_id].type != "composition":
        # If acceptance gate didn't fire, skip the wide-sheet check.
        return
    base = render_memory(mem, size=(64, 64))
    sheet = render_layers(mem, size=(64, 64))
    assert sheet.shape[0] == 64
    assert sheet.shape[1] > base.shape[1]
    assert sheet.dtype == np.uint8


def test_max_residuals_is_a_count_not_a_switch():
    """0.1 stacked at most one blob whatever the limit was."""
    X, Y = build_grid(96, 96)
    img = np.full((96, 96, 3), 0.2)
    for cx, cy, c in ((-0.5, -0.4, (1, 0.2, 0.2)), (0.5, 0.1, (0.2, 1, 0.3)), (-0.2, 0.6, (0.3, 0.4, 1))):
        a = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * 0.12 ** 2))[..., None]
        img = img * (1 - a) + np.array(c) * a
    err, blobs = [], []
    for limit in (0, 1, 3):
        m = encode_image(img, mode="structure", max_depth=0, max_residual_layers=limit)
        err.append(m.metrics["mse"])
        blobs.append(sum(n.type == "gaussian_blob" for n in m.nodes.values()))
    assert blobs[0] == 0 and blobs[1] == 1 and blobs[2] > 1
    assert err[0] > err[1] > err[2]
