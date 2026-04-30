"""Each primitive renders deterministically and serializes losslessly."""

import json

import numpy as np

from agvm.frame import build_grid
from agvm.io import load_memory, save_memory
from agvm.memory import Memory, Node
from agvm.primitives import REGISTRY, BASE_COMPLEXITY
from agvm.render import render_node


def _make_memory(node_type, params, children=()):
    m = Memory(root_id="r", nodes={})
    m.add(Node(id="r", type=node_type, params=params, children=list(children),
               complexity=BASE_COMPLEXITY[node_type]))
    return m


def _render_64(mem):
    X, Y = build_grid(64, 64)
    rgb, alpha = render_node(mem, mem.root_id, X, Y)
    return rgb, alpha


def test_constant_color_renders_uniform():
    mem = _make_memory("constant_color", {"rgb": [0.2, 0.4, 0.8]})
    rgb, alpha = _render_64(mem)
    assert np.allclose(rgb, np.array([0.2, 0.4, 0.8])[None, None, :])
    assert np.allclose(alpha, 1.0)


def test_linear_gradient_increases_along_x():
    mem = _make_memory("linear_gradient", {
        "c0": [0.5, 0.5, 0.5], "cx": [0.5, 0.0, 0.0], "cy": [0.0, 0.0, 0.0],
    })
    rgb, _ = _render_64(mem)
    # red channel should be lower on the left than the right
    assert rgb[..., 0].mean(axis=0)[0] < rgb[..., 0].mean(axis=0)[-1]


def test_axis_threshold_picks_correct_child():
    # below-threshold child is fully red, above-threshold child is fully blue
    mem = Memory(root_id="root", nodes={})
    mem.add(Node(id="red", type="constant_color", params={"rgb": [1, 0, 0]},
                 complexity=BASE_COMPLEXITY["constant_color"]))
    mem.add(Node(id="blue", type="constant_color", params={"rgb": [0, 0, 1]},
                 complexity=BASE_COMPLEXITY["constant_color"]))
    mem.add(Node(id="root", type="axis_threshold",
                 params={"axis": "y", "t": 0.0}, children=["blue", "red"],
                 complexity=BASE_COMPLEXITY["axis_threshold"]))
    rgb, _ = _render_64(mem)
    # top of image (y < 0) should be the "below" child = red
    assert rgb[0, 0, 0] == 1.0 and rgb[0, 0, 2] == 0.0
    assert rgb[-1, 0, 2] == 1.0 and rgb[-1, 0, 0] == 0.0


def test_checkerboard_alternates():
    mem = _make_memory("checkerboard", {
        "fx": 4.0, "fy": 4.0, "phase_x": 0.0, "phase_y": 0.0,
        "color_a": [0, 0, 0], "color_b": [1, 1, 1],
    })
    rgb, _ = _render_64(mem)
    # variance is high for an alternating pattern
    assert rgb.std() > 0.4


def test_gaussian_blob_alpha_peaks_at_center():
    mem = _make_memory("gaussian_blob", {
        "center": [0.0, 0.0], "sigma_x": 0.3, "sigma_y": 0.3,
        "color": [1, 1, 1],
    })
    _, alpha = _render_64(mem)
    h, w = alpha.shape
    assert alpha[h // 2, w // 2] > alpha[0, 0]
    assert alpha[h // 2, w // 2] > 0.95


def test_serialization_roundtrip(tmp_path):
    mem = _make_memory("checkerboard", {
        "fx": 3.5, "fy": 4.0, "phase_x": 0.5, "phase_y": 0.0,
        "color_a": [0.1, 0.2, 0.3], "color_b": [0.7, 0.8, 0.9],
    })
    p = tmp_path / "m.json"
    save_memory(mem, str(p))
    text = p.read_text()
    # spot check JSON shape
    blob = json.loads(text)
    assert blob["schema_version"] in (1, 2)
    assert blob["frame"]["convention"] == "centered_unit_y_down"

    rebuilt = load_memory(str(p))
    rgb_a, _ = _render_64(mem)
    rgb_b, _ = _render_64(rebuilt)
    assert np.array_equal(rgb_a, rgb_b)


def test_registry_covers_known_types():
    expected = {
        "constant_color", "linear_gradient", "radial_gradient",
        "axis_threshold", "line_threshold", "checkerboard", "square_wave",
        "dot_grid", "gaussian_blob", "low_freq_field", "residual_field",
        "composition", "interpretation",
    }
    assert expected <= set(REGISTRY.keys())
