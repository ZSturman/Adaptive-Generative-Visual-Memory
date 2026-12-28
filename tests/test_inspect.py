"""Phase 1: DAG-diagram rendering for a memory."""

from __future__ import annotations

import numpy as np

from agvm.inspect import render_dag_diagram
from agvm.update import add_interpretation


def test_dag_diagram_renders(encoded):
    mem = encoded["01_horizontal_split_blue_green.png"]
    img = render_dag_diagram(mem)
    assert img.dtype == np.uint8
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.shape[0] > 0 and img.shape[1] > 0


def test_dag_diagram_handles_interpretations(encoded):
    # Operate on a copy via JSON roundtrip to avoid mutating shared fixtures.
    from agvm.memory import Memory
    mem = Memory.from_dict(encoded["07_tree_like_nested_scene.png"].to_dict())
    parent = mem.root_id
    evidence = mem.nodes[parent].children[:1] or [parent]
    add_interpretation(mem, parent, "tree_like", evidence)

    img = render_dag_diagram(mem)
    # Image should be wider than the no-interpretation version because we
    # added a new node which goes into its own (or extra) layer.
    base = render_dag_diagram(encoded["07_tree_like_nested_scene.png"])
    assert img.shape[1] >= base.shape[1]


def test_dag_diagram_draws_shared_node_badge():
    """Phase 3: a node referenced by two parents should get the blue
    ×N badge — empirically, the badge introduces a small block of dark
    blue pixels that's absent from the unshared variant."""
    from agvm.memory import Memory, Node
    from agvm.primitives import BASE_COMPLEXITY

    def _mk(shared: bool) -> Memory:
        mem = Memory(root_id="root", nodes={})
        leaf = Node(id="leaf", type="constant_color",
                    params={"rgb": [0.5, 0.5, 0.5]},
                    complexity=BASE_COMPLEXITY["constant_color"])
        leaf2 = Node(id="leaf2", type="constant_color",
                     params={"rgb": [0.5, 0.5, 0.5]},
                     complexity=BASE_COMPLEXITY["constant_color"])
        wrap_a = Node(id="wrap_a", type="composition",
                      children=["leaf"],
                      complexity=BASE_COMPLEXITY["composition"])
        wrap_b = Node(id="wrap_b", type="composition",
                      children=["leaf" if shared else "leaf2"],
                      complexity=BASE_COMPLEXITY["composition"])
        root = Node(id="root", type="composition",
                    children=["wrap_a", "wrap_b"],
                    complexity=BASE_COMPLEXITY["composition"])
        for n in (leaf, wrap_a, wrap_b, root):
            mem.add(n)
        if not shared:
            mem.add(leaf2)
        return mem

    shared_mem = _mk(shared=True)
    unshared_mem = _mk(shared=False)
    assert shared_mem.ref_count("leaf") == 2
    assert unshared_mem.ref_count("leaf") == 1

    a = render_dag_diagram(shared_mem)
    b = render_dag_diagram(unshared_mem)

    # Count "deep blue" pixels (R<60, G<120, B>120) — the badge fill
    # color (20, 80, 160). The unshared diagram still has a blue root
    # outline; the shared diagram adds a filled blue rectangle.
    def _blue_count(img):
        m = (img[..., 0] < 60) & (img[..., 1] < 120) & (img[..., 2] > 120)
        return int(m.sum())

    assert _blue_count(a) > _blue_count(b) + 50, (
        f"shared={_blue_count(a)} unshared={_blue_count(b)}"
    )


def test_any_concept_name_can_be_drawn(monkeypatch):
    """Old Pillow falls back to a font that raises on such characters."""
    from PIL import ImageFont

    from agvm import add_interpretation, inspect
    from agvm.memory import Memory
    m = Memory(root_id="", nodes={})
    m.root_id = m.new_node("constant_color", params={"rgb": [0, 0, 0]}).id
    add_interpretation(m, m.root_id, "\u6d77 \u2265 caf\u00e9", [])
    inspect.render_dag_diagram(m)
    if hasattr(ImageFont, "load_default_imagefont"):
        monkeypatch.setattr(inspect, "load_font", lambda size: ImageFont.load_default_imagefont())
        inspect.render_dag_diagram(m)
