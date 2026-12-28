"""Shape primitives and the greedy shape encoder."""

import numpy as np
import pytest

from agvm import encode_image, load_memory, save_memory
from agvm.compare import mse
from agvm.frame import build_grid
from agvm.memory import Memory
from agvm.render import render_memory
from agvm.shapefit import DETAIL_LEVELS
from agvm.shapes import SHAPE_KINDS, bounds, coverage, crop, geometry, make_params, pixel_steps

GEO = {"ellipse": [0.1, -0.2, 0.5, 0.2, 0.6], "rectangle": [0.1, -0.2, 0.5, 0.2, 0.6],
       "gaussian_blob": [0.1, -0.2, 0.15, 0.06, 0.6], "triangle": [-0.5, -0.5, 0.6, -0.3, 0.0, 0.7]}
AREA = {"ellipse": np.pi * 0.1, "rectangle": 0.4, "triangle": 0.61, "gaussian_blob": 2 * np.pi * 0.009}


def cover(kind, geo, w=200, h=200):
    X, Y = build_grid(w, h)
    return coverage(kind, np.asarray(geo, float), X, Y, pixel_steps(X, Y))


@pytest.mark.parametrize("kind", SHAPE_KINDS)
@pytest.mark.parametrize("size", [(200, 200), (300, 120)])
def test_area_is_right_at_any_aspect(kind, size):
    c = cover(kind, GEO[kind], *size)
    assert c.min() >= 0 and c.max() <= 1
    assert c.mean() * 4 == pytest.approx(AREA[kind], rel=0.02)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_bounds_and_crop_contain_the_shape(kind):
    X, Y = build_grid(90, 60)
    geo = np.asarray(GEO[kind], float)
    c = cover(kind, geo, 90, 60)
    window = crop(kind, geo, X, Y)
    outside = c.copy()
    outside[window] = 0
    assert outside.max() == 0
    x0, x1, y0, y1 = bounds(kind, geo)
    assert x0 < x1 and y0 < y1


def test_triangle_winding_and_degenerate():
    a = GEO["triangle"]
    assert np.allclose(cover("triangle", a), cover("triangle", a[2:4] + a[0:2] + a[4:6]))
    assert cover("triangle", [0, 0, 0.5, 0.5, 1, 1]).max() == 0


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_params_round_trip(kind):
    p = make_params(kind, np.asarray(GEO[kind]), [0.1, 0.5, 1.2], 0.6)
    assert np.allclose(geometry(kind, p), GEO[kind], atol=6e-4)
    assert p["color"][2] == 1.0 and p["alpha"] == 0.6


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_cropped_composition_equals_full_render(kind):
    """The fast path and a transform-wrapped (uncropped) path must agree."""
    def mem(wrapped):
        m = Memory(root_id="", nodes={})
        bg = m.new_node("constant_color", params={"rgb": [0.2, 0.3, 0.4]}).id
        s = m.new_node(kind, params=make_params(kind, np.asarray(GEO[kind]), [1, 0.5, 0], 0.7))
        if wrapped:
            s = m.new_node("composition", children=[s.id], frame_transform={"translate": [0.0, 0.0]})
        m.root_id = m.new_node("composition", children=[bg, s.id]).id
        return render_memory(m, (70, 50))
    assert np.abs(mem(False).astype(int) - mem(True)).max() <= 1


def test_same_layout_at_any_size():
    m = encode_image(scene(), mode="shapes", shapes=12)
    small = render_memory(m, (64, 64)) / 255.0
    big = render_memory(m, (256, 256)) / 255.0
    assert mse(small, big.reshape(64, 4, 64, 4, 3).mean(axis=(1, 3))) < 5e-4


def scene(size=80):
    X, Y = build_grid(size, size)
    img = np.full((size, size, 3), [0.9, 0.9, 0.85])
    img[((X + 0.4) / 0.4) ** 2 + ((Y + 0.2) / 0.25) ** 2 < 1] = [0.8, 0.1, 0.1]
    img[(np.abs(X - 0.5) < 0.25) & (np.abs(Y - 0.4) < 0.3)] = [0.1, 0.2, 0.7]
    return img


def test_few_shapes_explain_a_simple_scene():
    m = encode_image(scene(), mode="shapes", shapes=6)
    assert len(m.nodes) <= 8
    assert m.metrics["psnr"] > 25


def test_more_detail_is_more_faithful():
    img = np.random.default_rng(0).random((12, 12, 3)).repeat(8, 0).repeat(8, 1)
    err = [encode_image(img, mode="shapes", shapes=n).metrics["mse"] for n in (0, 10, 60)]
    assert err[0] > err[1] > err[2]
    counts = [d.shapes for d in DETAIL_LEVELS.values()]
    assert counts == sorted(counts)


def test_kinds_and_budget_are_respected():
    m = encode_image(scene(), mode="shapes", shapes=9, kinds=("triangle",), share=False)
    kinds = [n.type for n in m.nodes.values() if n.type in SHAPE_KINDS]
    assert 0 < len(kinds) <= 9 and set(kinds) == {"triangle"}


def test_flat_image_needs_no_shapes():
    m = encode_image(np.full((40, 40, 3), 0.5))
    assert [n.type for n in m.nodes.values()] == ["constant_color"]


def test_encoding_is_deterministic(tmp_path):
    a, b = (encode_image(scene(), shapes=15) for _ in range(2))
    assert a.nodes == b.nodes
    c = encode_image(scene(), shapes=15, seed=1)
    assert c.nodes != a.nodes


def test_photo_like_content_beats_the_structure_stage():
    """0.1 had only whole-image primitives and fell back to an 8x8 blur."""
    rng = np.random.default_rng(1)
    X, Y = build_grid(96, 96)
    img = np.full((96, 96, 3), 0.5)
    for _ in range(40):
        cx, cy, r = *rng.uniform(-1, 1, 2), rng.uniform(0.08, 0.35)
        img[(X - cx) ** 2 + (Y - cy) ** 2 < r * r] = rng.random(3)
    old = encode_image(img, mode="structure").metrics["psnr"]
    assert encode_image(img, detail="medium").metrics["psnr"] > old + 5


def test_shape_memory_round_trips(tmp_path):
    m = encode_image(scene(), shapes=10)
    for name in ("m.json", "m.json.gz"):
        again = load_memory(save_memory(m, tmp_path / name))
        assert np.array_equal(render_memory(m, (50, 40)), render_memory(again, (50, 40)))


@pytest.mark.parametrize("kwargs", [
    {"mode": "magic"}, {"detail": "extreme"}, {"shapes": -1}, {"kinds": ("hexagon",)},
    {"kinds": ()}, {"focus": 2}, {"max_depth": -1}])
def test_bad_encode_options(kwargs):
    with pytest.raises(ValueError):
        encode_image(scene(24), **kwargs)


@pytest.mark.parametrize("kind", SHAPE_KINDS)
def test_windowed_scoring_equals_whole_grid(kind, monkeypatch):
    """Cropping is an optimization only; it must not change any score."""
    from agvm.shapefit import Canvas
    rng = np.random.default_rng(4)
    target, base = rng.random((40, 60, 3)), rng.random((40, 60, 3))
    canvas = Canvas(target, base, rng.random((40, 60)) + 0.1, [])
    geo = np.asarray(GEO[kind], float) * 0.4 + rng.normal(0, 0.01, (6, len(GEO[kind])))
    if kind != "triangle":
        geo[:, 2:4] = np.abs(geo[:, 2:4]) * (0.3 if kind == "gaussian_blob" else 1)
    assert not isinstance(canvas.window(kind, geo), slice)
    color, gain = canvas.score(kind, geo, np.ones(6))
    monkeypatch.setattr(canvas, "window", lambda *a: slice(None))
    full_color, full_gain = canvas.score(kind, geo, np.ones(6))
    assert np.allclose(color, full_color, atol=1e-4)
    assert np.allclose(gain, full_gain, rtol=1e-3, atol=1e-7)
