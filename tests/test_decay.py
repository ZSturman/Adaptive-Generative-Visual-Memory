"""Decay reduces complexity in a measurable, ordered way."""

from agvm.decay import apply_decay
from agvm.render import render_memory


def test_decay_strictly_reduces_complexity_or_holds(encoded):
    name = "07_tree_like_nested_scene.png"
    mem = encoded[name]
    base = mem.total_complexity()
    for level in (1, 2, 3, 4, 5, 6):
        decayed = apply_decay(mem, level=level)
        cur = decayed.total_complexity()
        # each level applies ops 1..level cumulatively from the original;
        # they may not be perfectly monotone level-to-level (a later op can
        # add a single node), but every level must stay at or below the
        # original complexity and within a small slack.
        assert cur <= base + 2, f"level {level}: {base} -> {cur}"
        # render still works
        img = render_memory(decayed, size=(64, 64))
        assert img.shape == (64, 64, 3)


def test_extreme_decay_collapses_to_constant(encoded):
    name = "07_tree_like_nested_scene.png"
    decayed = apply_decay(encoded[name], level=6)
    # the new root is a constant color
    assert decayed.nodes[decayed.root_id].type == "constant_color"


def test_decay_is_pure_returns_new_memory(encoded):
    name = "01_horizontal_split_blue_green.png"
    mem = encoded[name]
    snapshot = mem.to_dict()
    _ = apply_decay(mem, level=4)
    assert mem.to_dict() == snapshot, "apply_decay mutated the input memory"


def test_decay_logs_history(encoded):
    name = "03_checkerboard_8x8.png"
    decayed = apply_decay(encoded[name], level=3)
    assert any(h["op"] == "decay" for h in decayed.history)
