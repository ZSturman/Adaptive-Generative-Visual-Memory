"""Save / load / re-render must produce byte-identical output."""

import numpy as np

from agvm.io import load_memory, save_memory
from agvm.render import render_memory


def test_roundtrip_render_identical(tmp_path, encoded):
    name = "01_horizontal_split_blue_green.png"
    mem = encoded[name]
    p = tmp_path / "m.json"
    save_memory(mem, str(p))
    reloaded = load_memory(str(p))
    a = render_memory(mem, size=(96, 96))
    b = render_memory(reloaded, size=(96, 96))
    assert np.array_equal(a, b)


def test_roundtrip_preserves_node_count_and_structure(tmp_path, encoded):
    name = "07_tree_like_nested_scene.png"
    mem = encoded[name]
    p = tmp_path / "m.json"
    save_memory(mem, str(p))
    reloaded = load_memory(str(p))
    assert reloaded.root_id == mem.root_id
    assert set(reloaded.nodes.keys()) == set(mem.nodes.keys())
    for nid in mem.nodes:
        assert reloaded.nodes[nid].type == mem.nodes[nid].type
        assert reloaded.nodes[nid].children == mem.nodes[nid].children
