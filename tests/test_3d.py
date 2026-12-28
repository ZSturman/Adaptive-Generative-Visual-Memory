"""Phase 4: 3D frames (centered unit cube) for depth-bearing inputs.

Tests cover:

* schema migration (v1 files load with ``dims=2``);
* :class:`FrameTransform` 3D fields round-trip through to_dict/from_dict
  cleanly and keep 2D byte-identity;
* :func:`render_gaussian_blob_3d` produces the same 2D footprint as
  :func:`render_gaussian_blob` (z is purely a depth-buffer concern);
* :func:`render_rgbd` returns ``(rgb_uint8, depth_float)`` and resolves
  occlusion by depth (foreground hides background);
* :func:`encode_rgbd` clusters by depth, produces a ``dims=3`` memory
  whose render and depth-MSE stay below tolerances on a synthetic
  scene, and respects depth ordering of clusters.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from agvm.encoder import encode_rgbd
from agvm.frame import FrameTransform, build_grid, is_identity
from agvm.io import load_memory, save_memory
from agvm.memory import Memory, Node, SCHEMA_VERSION
from agvm.primitives import BASE_COMPLEXITY, REGISTRY
from agvm.render import _collect_3d_leaves, render_memory, render_rgbd


# ---------------------------------------------------------------------------
# 1. schema


def test_schema_version_is_v3():
    assert SCHEMA_VERSION == 3


def test_v1_dict_loads_and_is_upgraded_with_dims_2():
    """A hand-rolled v1 dict (no ``dims`` field, ``schema_version=1``)
    must load successfully and behave as a 2D memory."""
    d = {
        "schema_version": 1,
        "frame": {"convention": "centered_unit_y_down",
                  "extent": [[-1, 1], [-1, 1]]},
        "root_id": "root",
        "nodes": {
            "root": {"id": "root", "type": "constant_color",
                     "params": {"rgb": [0.2, 0.4, 0.8]},
                     "children": [], "frame_transform": None,
                     "interpretations": [], "evidence": [],
                     "complexity": 1, "fit": {}},
        },
        "metrics": {}, "history": [],
    }
    mem = Memory.from_dict(d)
    assert mem.dims == 2
    # On save, schema is upgraded.
    assert mem.to_dict()["schema_version"] == SCHEMA_VERSION
    assert mem.to_dict()["dims"] == 2


# ---------------------------------------------------------------------------
# 2. FrameTransform 3D


def test_frame_transform_3d_roundtrip():
    ft = FrameTransform(translate=(0.1, -0.2), scale=(2.0, 1.5),
                        translate_z=0.3, scale_z=0.5)
    d = ft.to_dict()
    assert d["translate_z"] == 0.3
    assert d["scale_z"] == 0.5
    ft2 = FrameTransform.from_dict(d)
    assert ft2 == ft


def test_frame_transform_2d_roundtrip_byte_clean():
    """A pure-2D transform must NOT emit ``translate_z``/``scale_z`` in
    its dict form, so v1 memories round-trip byte-identically."""
    ft = FrameTransform(translate=(0.1, -0.2), scale=(2.0, 1.5))
    d = ft.to_dict()
    assert "translate_z" not in d
    assert "scale_z" not in d
    assert is_identity(FrameTransform()) is True


# ---------------------------------------------------------------------------
# 3. gaussian_blob_3d primitive


def test_gaussian_blob_3d_2d_footprint_matches_2d_blob():
    """The 2D rendering footprint of a ``gaussian_blob_3d`` should match
    the equivalent ``gaussian_blob`` (depth is consumed only by the
    compositor, not the per-primitive renderer)."""
    X, Y = build_grid(48, 48)

    a = Node(id="a", type="gaussian_blob", params={"center": [0.1, -0.2], "sigma_x": 0.2, "sigma_y": 0.15,
                  "color": [0.7, 0.3, 0.1]})
    b = Node(id="b", type="gaussian_blob_3d", params={"center": [0.1, -0.2, 0.4], "sigma_x": 0.2, "sigma_y": 0.15,
                  "sigma_z": 0.1, "color": [0.7, 0.3, 0.1]})

    rgb_a, a_a = REGISTRY["gaussian_blob"](a, None, X, Y, lambda *a, **k: None)
    rgb_b, a_b = REGISTRY["gaussian_blob_3d"](b, None, X, Y, lambda *a, **k: None)
    assert np.allclose(rgb_a, rgb_b, atol=1e-12)
    assert np.allclose(a_a, a_b, atol=4e-6)      # 2D blobs are cut off at 5 sigma


# ---------------------------------------------------------------------------
# 4. render_rgbd: occlusion + depth buffer


def _two_blob_3d_memory(z_red: float, z_blue: float) -> Memory:
    mem = Memory(root_id="root", nodes={}, dims=3)
    red = Node(id="red", type="gaussian_blob_3d",
               params={"center": [0.0, 0.0, z_red],
                       "sigma_x": 0.25, "sigma_y": 0.25, "sigma_z": 0.05,
                       "color": [1.0, 0.0, 0.0]},
               complexity=BASE_COMPLEXITY["gaussian_blob_3d"])
    blue = Node(id="blue", type="gaussian_blob_3d",
                params={"center": [0.0, 0.0, z_blue],
                        "sigma_x": 0.25, "sigma_y": 0.25, "sigma_z": 0.05,
                        "color": [0.0, 0.0, 1.0]},
                complexity=BASE_COMPLEXITY["gaussian_blob_3d"])
    root = Node(id="root", type="composition",
                children=["red", "blue"],
                complexity=BASE_COMPLEXITY["composition"])
    for n in (red, blue, root):
        mem.add(n)
    return mem


def test_render_rgbd_returns_rgb_and_depth():
    mem = _two_blob_3d_memory(z_red=+0.5, z_blue=-0.5)
    rgb, depth = render_rgbd(mem, size=(64, 64))
    assert rgb.dtype == np.uint8 and rgb.shape == (64, 64, 3)
    assert depth.dtype == np.float64 and depth.shape == (64, 64)


def test_render_rgbd_red_in_front_hides_blue():
    """Red at z=+0.5 (near) over blue at z=-0.5 (far) -> center is red."""
    mem = _two_blob_3d_memory(z_red=+0.5, z_blue=-0.5)
    rgb, _ = render_rgbd(mem, size=(64, 64))
    cx, cy = 32, 32
    assert rgb[cy, cx, 0] > 200, f"R={rgb[cy,cx,0]}"
    assert rgb[cy, cx, 2] < 80, f"B={rgb[cy,cx,2]}"


def test_render_rgbd_blue_in_front_hides_red():
    mem = _two_blob_3d_memory(z_red=-0.5, z_blue=+0.5)
    rgb, _ = render_rgbd(mem, size=(64, 64))
    cy, cx = 32, 32
    assert rgb[cy, cx, 2] > 200
    assert rgb[cy, cx, 0] < 80


def test_render_rgbd_depth_buffer_records_frontmost():
    mem = _two_blob_3d_memory(z_red=+0.5, z_blue=-0.5)
    _, depth = render_rgbd(mem, size=(64, 64))
    cy, cx = 32, 32
    # The center pixel should record the frontmost (red, z=+0.5).
    assert abs(depth[cy, cx] - 0.5) < 1e-6, depth[cy, cx]


# ---------------------------------------------------------------------------
# 5. round-trip a 3D memory


def test_3d_memory_save_load_roundtrip():
    mem = _two_blob_3d_memory(z_red=+0.4, z_blue=-0.4)
    rgb_a, depth_a = render_rgbd(mem, size=(48, 48))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m3d.json")
        save_memory(mem, path)
        loaded = load_memory(path)
    assert loaded.dims == 3
    rgb_b, depth_b = render_rgbd(loaded, size=(48, 48))
    assert np.array_equal(rgb_a, rgb_b)
    assert np.allclose(depth_a, depth_b, equal_nan=True)


# ---------------------------------------------------------------------------
# 6. encode_rgbd on a synthetic scene


def _synth_rgbd(size: int = 96):
    """Three colored disks at three different depths."""
    X, Y = build_grid(size, size)
    rgb = np.full((size, size, 3), 0.05, dtype=np.float64)
    depth = np.full((size, size), -0.9, dtype=np.float64)
    disks = [
        # (cx, cy, r, color, z)
        (-0.4, -0.3, 0.30, [0.9, 0.2, 0.2], -0.4),
        (0.40, -0.20, 0.25, [0.2, 0.8, 0.3], 0.0),
        (0.05, 0.40, 0.35, [0.2, 0.3, 0.9], 0.6),
    ]
    for cx, cy, r, color, z in disks:
        m = ((X - cx) ** 2 + (Y - cy) ** 2) <= r * r
        rgb[m] = np.array(color)
        # Painter's order: deeper disks paint first, but later disks
        # overwrite where they overlap, so we emulate near-on-top by
        # sorting by z ascending then painting:
    rgb_acc = np.full((size, size, 3), 0.05, dtype=np.float64)
    depth_acc = np.full((size, size), -0.9, dtype=np.float64)
    for cx, cy, r, color, z in sorted(disks, key=lambda d: d[4]):
        m = ((X - cx) ** 2 + (Y - cy) ** 2) <= r * r
        rgb_acc[m] = np.array(color)
        depth_acc[m] = z
    rgb_u8 = (rgb_acc * 255.0 + 0.5).astype(np.uint8)
    return rgb_u8, depth_acc


def test_encode_rgbd_produces_3d_memory():
    rgb_u8, depth = _synth_rgbd(96)
    mem = encode_rgbd(rgb_u8, depth, k=3)
    assert mem.dims == 3
    # A backdrop plane plus k - 1 shapes, sorted far -> near.
    root = mem.nodes[mem.root_id]
    assert root.type == "composition" and len(root.children) == 3
    assert mem.nodes[root.children[0]].type == "constant_color"
    zs = [leaf[1] for leaf in _collect_3d_leaves(mem, mem.root_id)]
    assert zs == sorted(zs), zs


def test_encode_rgbd_recovers_a_layered_scene():
    """0.1 scored about 15 dB and a depth error of 0.5 on this kind of scene."""
    rgb_u8, depth = _synth_rgbd(96)
    mem = encode_rgbd(rgb_u8, depth, k=4)
    assert mem.metrics["psnr"] > 25, mem.metrics
    assert mem.metrics["depth_mse"] < 0.01, mem.metrics


def test_encode_rgbd_round_trip_preserves_depth_metric():
    rgb_u8, depth = _synth_rgbd(96)
    mem = encode_rgbd(rgb_u8, depth, k=3)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rgbd.json")
        save_memory(mem, path)
        loaded = load_memory(path)
    assert loaded.dims == 3
    rgb_a, depth_a = render_rgbd(mem, size=(96, 96))
    rgb_b, depth_b = render_rgbd(loaded, size=(96, 96))
    assert np.array_equal(rgb_a, rgb_b)
    assert np.allclose(depth_a, depth_b, equal_nan=True)


# ---------------------------------------------------------------------------
# 7. 2D path is unchanged


def test_render_memory_2d_unchanged_after_phase4():
    """A pure-2D memory must render identically through the public
    ``render_memory`` after the Phase 4 changes."""
    from agvm.primitives import BASE_COMPLEXITY as BC
    mem = Memory(root_id="root", nodes={}, dims=2)
    root = Node(id="root", type="constant_color",
                params={"rgb": [0.1, 0.5, 0.8]},
                complexity=BC["constant_color"])
    mem.add(root)
    img = render_memory(mem, size=(16, 16))
    assert img.shape == (16, 16, 3)
    expected = np.array([26, 128, 204], dtype=np.uint8)
    # Approximate due to int rounding (0.1*255 ~= 25.5).
    assert np.allclose(img[0, 0], expected, atol=1)
