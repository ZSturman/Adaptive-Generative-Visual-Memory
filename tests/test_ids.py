"""Ids are counted, so the same input gives the same file, apart from time stamps."""

import copy
import json

import numpy as np
import pytest
from test_decay import busy_image

from agvm import Memory, add_interpretation, decay_series, encode_image
from agvm.styles import STYLES


def picture(memory):
    d = memory.to_dict()
    return json.dumps({k: v for k, v in d.items() if k != "history"})


@pytest.mark.parametrize("options", [{"detail": "low"}, {"mode": "structure", "max_depth": 3}])
def test_encoding_and_forgetting_repeat_exactly(options):
    split = np.zeros((48, 64, 3), np.uint8)
    split[:, :30], split[:24, 30:], split[24:, 30:] = (200, 40, 40), (30, 90, 200), (240, 220, 80)
    for image in (busy_image(), split):
        a, b = encode_image(image, **options), encode_image(image, **options)
        assert picture(a) == picture(b)
        for style in STYLES:
            for x, y in zip(decay_series(a, [0.2, 0.6, 1], style=style),
                            decay_series(b, [0.2, 0.6, 1], style=style)):
                assert picture(x) == picture(y)
        one = decay_series(a, [0.6])[0]
        assert picture(one) == picture(decay_series(a, [0.2, 0.6, 1])[1]), "depends on the other strengths"


def test_new_ids_avoid_labels_and_everything_forgotten():
    m = encode_image(busy_image(), detail="low")
    last = m.nodes[m.root_id].children[-1]
    label = add_interpretation(m, m.root_id, "corner", [last])
    for strength in (0.3, 0.9, 1):
        faded = decay_series(m, [strength])[0]
        assert faded.nodes[label].params["concept"] == "corner"
        new = set(faded.nodes) - set(m.nodes)
        assert len(new) <= 2
        again = add_interpretation(faded, faded.root_id, "later", [])
        assert again not in m.nodes


def test_ids_are_never_reused_and_old_random_ids_still_work():
    m = Memory(root_id="", nodes={})
    a = m.new_node("composition").id
    b = m.new_node("composition").id
    del m.nodes[b]
    assert m.new_node("composition").id not in (a, b)
    old = {"schema_version": 3, "root_id": "nab12cd34", "nodes": {
        "nab12cd34": {"type": "composition", "children": ["n12345678", "root"]},
        "n12345678": {"type": "constant_color", "params": {"rgb": [0, 0, 0]}},
        "root": {"type": "constant_color", "params": {"rgb": [1, 1, 1]}}}}
    m = Memory.from_dict(copy.deepcopy(old))
    assert m.new_node("composition").id == "n12345679"
    assert set(old["nodes"]) < set(m.nodes)


def test_a_huge_number_as_id_is_harmless():
    name = "n" + "9" * 5000
    m = Memory.from_dict({"root_id": name, "nodes": {name: {"type": "constant_color",
                                                            "params": {"rgb": [0, 0, 0]}}}})
    assert m.new_node("composition").id == "n0"
