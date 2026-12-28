"""Decay forgets progressively, monotonically, and least-important first."""

import numpy as np
import pytest

from agvm import add_interpretation
from agvm.compare import mse
from agvm.decay import apply_decay, decay_series
from agvm.encoder import encode_image
from agvm.frame import build_grid
from agvm.importance import (BASELINES, IMPORTANCE_MODELS, ImportanceModel, contrast_map,
                             saliency_map)
from agvm.memory import Memory, Node
from agvm.recall import validate
from agvm.render import render_memory

STRENGTHS = [i / 10 for i in range(11)]


def busy_image(size=96):
    """Sky, ground, a large sun and a scatter of small specks."""
    X, Y = build_grid(size, size)
    img = np.where((Y > 0.2)[..., None], [0.25, 0.45, 0.2], [0.45, 0.65, 0.9])
    img[(X - 0.35) ** 2 + (Y + 0.4) ** 2 < 0.09] = [1.0, 0.8, 0.1]
    rng = np.random.default_rng(3)
    for _ in range(25):
        cx, cy = rng.uniform(-0.9, 0.9, 2)
        img[(X - cx) ** 2 + (Y - cy) ** 2 < 0.0012] = rng.random(3)
    return img


@pytest.fixture(scope="module")
def busy():
    return encode_image(busy_image(), detail="low")


@pytest.fixture(scope="module")
def series(busy):
    return decay_series(busy, STRENGTHS)


def test_complexity_never_increases_on_any_sample(encoded):
    """0.1 ended level 6 with *more* complexity than it started with."""
    for name, mem in encoded.items():
        c = [mem.total_complexity()] + [apply_decay(mem, n).total_complexity() for n in range(1, 7)]
        assert c == sorted(c, reverse=True), (name, c)
        assert c[-1] == 1, name


def test_every_state_passes_validation(encoded):
    """0.1 left orphaned nodes behind, failing its own validator."""
    for name, mem in encoded.items():
        for m in decay_series(mem, [0.3, 0.6, 1.0]):
            assert validate(m) == [], name


def test_every_level_changes_a_detailed_memory(busy, series):
    """0.1 levels 1-5 often did nothing."""
    pics = [render_memory(busy, (64, 64))] + [
        render_memory(apply_decay(busy, n), (64, 64)) for n in range(1, 7)]
    for a, b in zip(pics, pics[1:]):
        assert mse(a, b) > 0


def test_error_grows_gradually(busy, series):
    ref = render_memory(busy, (64, 64))
    err = [mse(ref, render_memory(m, (64, 64))) for m in series]
    assert err[0] == 0.0
    assert all(b >= a - 2e-4 for a, b in zip(err, err[1:])), err
    # No single step may throw away most of the picture before the end.
    assert err[5] < 0.6 * err[-1], err


def test_forgotten_layers_never_return(series):
    alive = [{(n.type, str(n.params.get("center", n.params.get("points"))))
              for n in m.nodes.values() if "color" in n.params} for m in series]
    for before, after in zip(alive, alive[1:]):
        assert after <= before


def test_structure_outlives_specks(series):
    """Half forgotten, the sun, sky and ground are all still in place."""
    img = render_memory(series[5], (64, 64)).astype(float) / 255
    sun, sky, ground = img[19, 43], img[6, 6], img[58, 10]
    assert sun[0] - sun[2] > 0.3, sun
    assert sky[2] - sky[0] > 0.2, sky
    assert ground[1] - ground[2] > 0.1, ground


def test_full_decay_is_the_mean_color(busy):
    """0.1 used an arbitrary pattern color, e.g. one square of a checkerboard."""
    mean = render_memory(busy, (64, 64)).reshape(-1, 3).mean(axis=0)
    final = render_memory(apply_decay(busy, 6), (4, 4))
    assert np.ptp(final.reshape(-1, 3), axis=0).max() == 0
    assert np.abs(final[0, 0] - mean).max() < 3


def test_checkerboard_decays_to_mean_not_to_one_square(encoded):
    final = render_memory(apply_decay(encoded["03_checkerboard_8x8.png"], 6), (2, 2))
    assert np.abs(final.astype(int) - 135).max() < 12


def test_decay_never_moves_things_in_depth():
    """0.1 quantised 3D positions as if they were colors."""
    m = Memory(root_id="", nodes={}, dims=3)
    kids = [m.new_node("constant_color", params={"rgb": [0.1, 0.1, 0.1]}, complexity=1,
                       frame_transform={"translate_z": -0.9}).id]
    for i in range(6):
        kids.append(m.new_node("gaussian_blob_3d", complexity=7, params={
            "center": [-0.8 + 0.3 * i, 0.2 * (-1) ** i, -0.5 + 0.2 * i],
            "sigma_x": 0.1, "sigma_y": 0.1, "sigma_z": 0.1, "color": [0.15 * i, 0.5, 0.9]}).id)
    m.root_id = m.new_node("composition", children=kids, complexity=1).id
    allowed = {tuple(n.params["center"]) for n in m.nodes.values() if "center" in n.params}
    for d in decay_series(m, STRENGTHS):
        assert d.dims == 3 and validate(d) == []
        assert {tuple(n.params["center"]) for n in d.nodes.values()
                if "center" in n.params} <= allowed


def test_decay_is_pure(busy):
    snapshot = busy.to_dict()
    decay_series(busy, [0.5, 1.0])
    assert busy.to_dict() == snapshot


def test_series_matches_single_calls(busy, series):
    one = apply_decay(busy, strength=0.4)
    assert np.array_equal(render_memory(one, (48, 48)), render_memory(series[4], (48, 48)))


def test_strength_zero_is_identity(busy, series):
    assert series[0].nodes == busy.nodes


def test_survivors_absorb_what_was_lost():
    """Dropping a layer shifts the colors beneath it toward the average."""
    m = Memory(root_id="", nodes={})
    bg = m.new_node("constant_color", params={"rgb": [0.0, 0.0, 0.0]}, complexity=1).id
    a = m.new_node("rectangle", params={"center": [0, 0], "radii": [0.8, 0.8],
                                        "color": [0.5, 0.5, 0.5]}, complexity=6).id
    b = m.new_node("rectangle", params={"center": [0, 0], "radii": [0.3, 0.3],
                                        "color": [0.9, 0.9, 0.9]}, complexity=6).id
    m.root_id = m.new_node("composition", children=[bg, a, b], complexity=1).id
    d = apply_decay(m, strength=0.3)
    left = [n for n in d.nodes.values() if n.type == "rectangle"]
    assert len(left) == 1 and left[0].params["radii"] == [0.8, 0.8]
    assert 0.52 < left[0].params["color"][0] < 0.62


def test_concepts_survive_and_protect_their_evidence(busy):
    root = busy.nodes[busy.root_id]
    ends = [m for m in decay_series(busy, [0.6, 1.0])]
    kept = {str(n.params) for n in ends[0].nodes.values()}
    # Label a layer that would normally be gone by strength 0.6.
    lost = [c for c in root.children[1:] if not any(
        str(busy.nodes[c].params.get("center", busy.nodes[c].params.get("points"))) in k
        for k in kept)]
    m = Memory.from_dict(busy.to_dict())
    add_interpretation(m, m.root_id, "keepsake", [lost[0]])
    end = apply_decay(m, 6)
    labels = [n for n in end.nodes.values() if n.type == "interpretation"]
    assert [n.params["concept"] for n in labels] == ["keepsake"]
    assert labels[0].evidence == [] and validate(end) == []

    def survival(mem, nid):
        return sum(nid in d.nodes for d in decay_series(mem, STRENGTHS))
    assert survival(m, lost[0]) >= survival(busy, lost[0])


@pytest.mark.parametrize("name", IMPORTANCE_MODELS + BASELINES)
def test_every_importance_model_runs(busy, name):
    out = decay_series(busy, [0.4, 0.8], importance=name)
    assert out[0].total_complexity() >= out[1].total_complexity()
    assert out[0].metrics["decay_importance"] == name


def test_models_beat_random_order(busy):
    ref = render_memory(busy, (64, 64))

    def loss(name):
        return np.mean([mse(ref, render_memory(m, (64, 64)))
                        for m in decay_series(busy, STRENGTHS[1:-1], importance=name)])
    for name in IMPORTANCE_MODELS:
        assert loss(name) < loss("random"), name


def test_importance_maps_highlight_the_odd_one_out():
    img = np.full((64, 64, 3), 0.5)
    img[24:34, 24:34] = [1.0, 0.1, 0.1]
    for fn in (saliency_map, contrast_map):
        w = fn(img)
        assert w[20:38, 20:38].mean() > 2 * w[:10, :10].mean()
        assert w.mean() == pytest.approx(1.0)


def test_structure_model_ignores_texture_more_than_layout():
    ref = np.full((64, 64, 3), 0.5)
    noise = np.indices((64, 64)).sum(0) % 2 - 0.5
    layout = np.where(np.arange(64) < 32, -0.5, 0.5)[None].repeat(64, 0)
    model = ImportanceModel("structure", ref)
    cost = [model.cost(np.repeat(d[..., None], 3, 2).astype(np.float32)) for d in (noise, layout)]
    assert cost[1] > 3 * cost[0]


@pytest.mark.parametrize("kwargs", [
    {}, {"level": 0}, {"level": 7}, {"level": 1, "strength": 0.5}, {"strength": 1.5},
    {"strength": -0.1}, {"strength": 0.5, "importance": "vibes"}])
def test_bad_arguments_are_rejected(kwargs):
    m = Memory(root_id="a", nodes={"a": Node("a", "constant_color", {"rgb": [0, 0, 0]}, complexity=1)})
    with pytest.raises(ValueError):
        apply_decay(m, **kwargs)
