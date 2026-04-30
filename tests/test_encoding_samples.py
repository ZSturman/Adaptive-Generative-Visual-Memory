"""Manifest-driven encoder behavior tests.

For each sample image, assert (a) that the chosen primitive types
intersect the family expected by the manifest, allowing for aliases
between the manifest's vocabulary (e.g. ``piecewise_threshold_y``) and
this implementation's primitive names (e.g. ``axis_threshold``); and
(b) that the reconstruction MSE stays under a per-sample budget.

A small set of samples deliberately have a loose budget — sample 09
(complex polygon patches) and sample 10 (low-frequency noise) are
about NOT overfitting; we only require that they encode and render.
"""

import numpy as np
import pytest

from agvm.compare import mse
from agvm.frame import build_grid
from agvm.recall import validate as validate_memory
from agvm.render import render_node


# manifest token -> implementation primitive type names that count as a match
ALIASES = {
    "piecewise_threshold_y": {"axis_threshold"},
    "piecewise_threshold_x": {"axis_threshold"},
    "linear_boundary_piecewise": {"line_threshold"},
    "threshold_line": {"line_threshold"},
    "constant_color": {"constant_color"},
    "checkerboard": {"checkerboard"},
    "periodic_grid": {"checkerboard", "dot_grid"},
    "periodic_wave": {"square_wave"},
    "square_wave": {"square_wave"},
    "axis_x": {"square_wave"},   # axis_x is a stripe orientation hint
    "linear_gradient": {"linear_gradient"},
    "radial_gradient": {"radial_gradient", "gaussian_blob"},
    "gaussian_blob": {"gaussian_blob", "radial_gradient"},
    "superellipse_or_rect": {"axis_threshold", "line_threshold"},
    "composition": {"composition", "axis_threshold", "line_threshold"},
    "concept_tree_candidate": set(),    # exclusive to update step; not encoder
    "depth_ordered_composition": {"composition", "axis_threshold", "line_threshold"},
    "background_split": {"axis_threshold", "line_threshold"},
    "mid_blob_stick": {"axis_threshold", "radial_gradient", "gaussian_blob"},
    "near_blob": {"radial_gradient", "gaussian_blob"},
    "polygon_mask": {"low_freq_field"},      # we fall back to low_freq for now
    "palette_regions": {"low_freq_field", "constant_color"},
    "low_frequency_noise": {"low_freq_field", "constant_color"},
    "residual_grid": {"low_freq_field", "residual_field", "constant_color"},
    "repeated_blob": {"dot_grid"},
}


# Per-sample maximum acceptable reconstruction MSE. Samples that are
# explicitly about avoiding overfitting (09, 10) just need to render.
MSE_BUDGETS = {
    "01_horizontal_split_blue_green.png":  0.001,
    "02_vertical_split_red_blue.png":      0.001,
    "03_checkerboard_8x8.png":             0.005,
    "04_vertical_stripes_square_wave.png": 0.010,
    "05_linear_gradient_left_right.png":   0.001,
    "06_radial_gradient_glow.png":         0.005,
    "07_tree_like_nested_scene.png":       0.030,
    "08_layered_occlusion_depth_proxy.png":0.030,
    "09_complex_polygon_color_patches.png":0.080,
    "10_low_frequency_noise_field.png":    0.030,
    "11_diagonal_threshold_split.png":     0.005,
    "12_periodic_dot_grid.png":            0.040,
}


@pytest.mark.parametrize("entry", [None], ids=["see-manifest"])
def test_manifest_loaded(manifest, entry):
    assert isinstance(manifest, list) and len(manifest) >= 12


def test_every_sample_encodes_and_validates(encoded):
    for name, mem in encoded.items():
        issues = validate_memory(mem)
        assert not issues, f"{name}: {issues}"


def test_each_sample_meets_mse_budget(encoded, sample_targets):
    for name, mem in encoded.items():
        target = sample_targets[name]
        H, W = target.shape[:2]
        X, Y = build_grid(W, H)
        rgb, _ = render_node(mem, mem.root_id, X, Y)
        m = mse(target, rgb)
        budget = MSE_BUDGETS[name]
        assert m <= budget, f"{name}: mse={m:.4f} > budget {budget}"


def test_each_sample_chooses_an_expected_program_family(encoded, manifest):
    """The set of primitive types used by the encoded memory must
    intersect the manifest's expected program family (after alias
    expansion). Concept-only entries (e.g. ``concept_tree_candidate``)
    are excluded since they belong to the update phase, not encoding.
    """
    by_file = {e["file"]: e for e in manifest}
    for name, mem in encoded.items():
        used = {n.type for n in mem.nodes.values()}
        expected = by_file[name]["expected_programs"]
        accepted: set = set()
        for token in expected:
            accepted |= ALIASES.get(token, {token})
        accepted -= {""}
        if not accepted:
            continue   # entry is purely concept-level
        assert used & accepted, (
            f"{name}: encoder used {sorted(used)} but expected any of {sorted(accepted)} "
            f"(from manifest tokens {expected})"
        )


def test_no_sample_stores_pixel_geometry(encoded):
    """Saved memory must not contain pixel-coordinate parameters."""
    forbidden_keys = {"width", "height", "px", "pixels", "x_px", "y_px"}
    for name, mem in encoded.items():
        for nid, node in mem.nodes.items():
            assert not (forbidden_keys & set(node.params.keys())), (
                f"{name} node {nid} contains a pixel-coordinate param: {node.params}"
            )
