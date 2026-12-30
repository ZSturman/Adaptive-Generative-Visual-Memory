"""Experimental forgetting styles: shapes wear out before they are gone."""

import json

import numpy as np
import pytest

from agvm import Memory, decay_series, encode_image, load_memory, render_memory, save_memory
from agvm.animation import style_sheet
from agvm.cli import main
from agvm.compare import mse
from agvm.frame import build_grid
from agvm.importance import blur
from agvm.io import dumps
from agvm.recall import validate
from agvm.shapes import SHAPE_KINDS, coverage, geometry, opacity, pixel_steps
from agvm.styles import STYLES, defocused, gray, matching_ellipse, parse_style
from test_decay import busy_image

STRENGTHS = [i / 10 for i in range(11)]
GRADUAL = [s for s in STYLES if s != "remove"]
SHAPES = {
    "ellipse": {"center": [0.1, 0.05], "radii": [0.5, 0.2], "rotate": 0.5, "color": [1, 0, 0]},
    "rectangle": {"center": [0, 0], "radii": [0.4, 0.25], "rotate": 0.3, "color": [1, 0, 0]},
    "triangle": {"points": [[-0.4, -0.4], [0.5, -0.1], [0, 0.5]], "color": [1, 0, 0]},
    "gaussian_blob": {"center": [0, 0], "sigma_x": 0.2, "sigma_y": 0.1, "color": [1, 0, 0]},
}


@pytest.fixture(scope="module")
def busy():
    return encode_image(busy_image(), detail="low")


@pytest.fixture(scope="module")
def plain(busy):
    return decay_series(busy, STRENGTHS)


def shapes(m):
    return {i for i, n in m.nodes.items() if n.type in SHAPE_KINDS}


@pytest.mark.parametrize("style", GRADUAL)
def test_gradual_styles_keep_the_promises_of_removal(busy, plain, style):
    series = decay_series(busy, STRENGTHS, style=style)
    c = [m.total_complexity() for m in series]
    assert c == sorted(c, reverse=True) and c[0] == busy.total_complexity()
    assert series[0].nodes == busy.nodes
    assert all(validate(m) == [] for m in series)
    for before, after in zip(series, series[1:]):
        assert shapes(after) <= shapes(before)
    for m, hard in zip(series, plain):
        assert shapes(hard) <= shapes(m)
    assert np.array_equal(render_memory(series[-1], (8, 8)), render_memory(plain[-1], (8, 8)))


def test_defocus_keeps_the_same_shapes_as_removal(busy, plain):
    for a, b in zip(plain, decay_series(busy, STRENGTHS, style="defocus")):
        assert shapes(a) == shapes(b) and b.total_complexity() <= a.total_complexity()


@pytest.mark.parametrize("style", GRADUAL)
def test_a_style_changes_the_picture_smoothly(busy, plain, style):
    """No step between close strengths is larger than the largest jump of plain removal."""
    fine = [i / 40 for i in range(41)]

    def jump(s):
        pics = [render_memory(m, (48, 48)) for m in decay_series(busy, fine, style=s)]
        return max(mse(a, b) for a, b in zip(pics, pics[1:]))
    assert jump(style) <= 1.05 * jump("remove")


def test_input_is_untouched_and_results_repeat(busy):
    before = busy.to_dict()
    a, b = (decay_series(busy, [0.4], style="progressive")[0] for _ in range(2))
    assert busy.to_dict() == before
    assert {i: a.nodes[i] for i in shapes(a)} == {i: b.nodes[i] for i in shapes(b)}
    assert np.array_equal(render_memory(a, (64, 64)), render_memory(b, (64, 64)))


@pytest.mark.parametrize("kind", SHAPES)
def test_softness_keeps_position_and_ink(kind):
    X, Y = build_grid(200, 200)
    steps = pixel_steps(X, Y)
    hard = opacity(kind, SHAPES[kind], X, Y, steps)
    soft = opacity(kind, {**SHAPES[kind], "soft": 0.5}, X, Y, steps)
    assert np.array_equal(hard, np.clip(coverage(kind, geometry(kind, SHAPES[kind]), X, Y, steps), 0, 1))
    assert soft.sum() == pytest.approx(hard.sum(), rel=0.12)
    for g in (X, Y):
        assert (soft * g).sum() / soft.sum() == pytest.approx((hard * g).sum() / hard.sum(), abs=0.02)
    assert np.abs(np.diff(soft, axis=1)).max() < 0.6 * max(np.abs(np.diff(hard, axis=1)).max(), 0.05)


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize("pixels", [2, 8, 30])
def test_defocus_looks_like_a_blur(kind, pixels):
    X, Y = build_grid(200, 200)
    steps = pixel_steps(X, Y)
    sharp = opacity(kind, SHAPES[kind], X, Y, steps)
    real = blur(np.pad(sharp, 100), pixels)[100:-100, 100:-100]
    s = pixels / 100
    ours = opacity(*defocused(kind, SHAPES[kind], (s, s))[:2], X, Y, steps)
    assert np.abs(ours - real).mean() < 0.4 * np.abs(sharp - real).mean() + 1e-3


@pytest.mark.parametrize("kind", ["triangle", "rectangle"])
def test_matching_ellipse_has_the_same_area_and_center(kind):
    X, Y = build_grid(300, 300)
    steps = pixel_steps(X, Y)
    a = coverage(kind, geometry(kind, SHAPES[kind]), X, Y, steps)
    b = coverage("ellipse", matching_ellipse(kind, SHAPES[kind]), X, Y, steps)
    assert b.sum() == pytest.approx(a.sum(), rel=0.02)
    assert (a * b).sum() > 0.8 * a.sum()


def test_soft_shapes_render_the_same_in_and_out_of_a_crop():
    m = Memory(root_id="", nodes={})
    bg = m.new_node("constant_color", params={"rgb": [0, 0, 0]}, complexity=1).id
    kids = [m.new_node(k, params={**p, "soft": 0.8, "alpha": 0.7}, complexity=6).id
            for k, p in SHAPES.items()]
    m.root_id = m.new_node("composition", children=[bg] + kids, complexity=1).id
    direct = render_memory(m, (90, 60))
    # An identity transform turns the cropping shortcut off.
    for k in kids:
        m.nodes[k].frame_transform = {"translate": [0.0, 0.0], "scale": [1.0, 1.0], "rotate": 0.0}
    assert np.abs(render_memory(m, (90, 60)).astype(int) - direct).max() <= 1


def test_desaturation_keeps_brightness():
    luma = np.array([0.299, 0.587, 0.114])
    c = np.array([0.9, 0.2, 0.4])
    assert gray(c, 1.0) @ luma == pytest.approx(c @ luma)
    assert np.ptp(gray(c, 1.0)) < 1e-9 and np.allclose(gray(c, 0.0), c)


def test_only_files_with_soft_shapes_use_the_new_schema(busy, plain, tmp_path):
    soft = decay_series(busy, [0.4], style="soften")[0]
    for m, version in ((busy, 3), (plain[4], 3), (soft, 4)):
        path = save_memory(m, tmp_path / "m.json")
        assert json.loads(open(path).read())["schema_version"] == version
        assert np.array_equal(render_memory(load_memory(path), (40, 40)), render_memory(m, (40, 40)))


def test_combinations_and_bad_names(busy):
    assert parse_style("soften+fade") == {"soften", "fade"}
    for bad in ("melt", "remove+fade", ""):
        with pytest.raises(ValueError):
            decay_series(busy, [0.5], style=bad)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            decay_series(busy, [0.5], style="fade", spread=bad)


def test_everything_is_gone_at_full_strength_even_with_a_huge_spread(busy):
    assert shapes(decay_series(busy, [1.0], style="fade", spread=1e15)[0]) == set()


@pytest.mark.filterwarnings("ignore:.* encountered in matmul")     # false on some Macs, see cli.py
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("style", STYLES)
def test_degenerate_shapes_do_no_harm(style):
    """Zero areas, needles, specks and shapes far outside the frame."""
    odd = [("triangle", {"points": [[0, 0], [0, 0], [0, 0]]}),
           ("triangle", {"points": [[-0.5, 0], [0, 0], [0.5, 0]]}),
           ("triangle", {"points": [[-0.9, -0.9], [0.9, 0.9], [0.9, 0.8999]]}),
           ("ellipse", {"center": [0, 0], "radii": [0, 0]}),
           ("ellipse", {"center": [0, 0], "radii": [1.5, 1e-7], "rotate": 0.7}),
           ("rectangle", {"center": [0.2, 0.2], "radii": [1e-9, 0.4]}),
           ("rectangle", {"center": [90, -90], "radii": [0.1, 0.1]}),
           ("gaussian_blob", {"center": [0, 0], "sigma_x": 0, "sigma_y": 0.3}),
           ("gaussian_blob", {"center": [0, 0], "sigma_x": 50, "sigma_y": 50, "alpha": 0.2}),
           ("ellipse", {"center": [0.1, 0.1], "radii": [0.5, 0.5], "alpha": 0.0, "soft": 1.0}),
           ("ellipse", {"center": [-0.3, 0.1], "radii": [0.4, 0.3], "soft": 0.5}),
           ("rectangle", {"center": [0.4, -0.4], "radii": [0.3, 0.3]})]
    m = Memory(root_id="", nodes={}, metrics={"source_size": [90, 60]})
    kids = [m.new_node("constant_color", params={"rgb": [0.5, 0.5, 0.5]}, complexity=1).id]
    kids += [m.new_node(k, params={**p, "color": [0.9, 0.1 * i % 1, 0.2]}, complexity=6).id
             for i, (k, p) in enumerate(odd)]
    m.root_id = m.new_node("composition", children=kids, complexity=1).id
    for d in decay_series(m, STRENGTHS, style=style):
        text = dumps(d)
        json.loads(text, parse_constant=lambda c: pytest.fail(f"{c} in the file"))
        assert "null" not in text and validate(d) == []
        assert render_memory(d, (45, 30)).shape == (30, 45, 3)


def test_command_line(busy, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    save_memory(busy, "m.json")
    assert main(["styles", "m.json", "--styles", "remove", "soften+fade", "--strengths", "0", "0.5",
                 "--size", "60x60", "-o", "s.png"]) == 0
    assert main(["decay", "m.json", "--strength", "0.5", "--style", "defocus", "-o", "d.json"]) == 0
    assert load_memory("d.json").metrics["decay_style"] == "defocus"
    assert main(["forget", "m.json", "--style", "progressive", "--frames", "3", "--size", "40x40",
                 "-o", "f.png"]) == 0
    with pytest.raises(SystemExit):
        main(["decay", "m.json", "--style", "melt"])
    assert "unknown style" in capsys.readouterr().err
    assert style_sheet(busy, [0.5], ["fade"], (50, 40)).shape == (24 + 44, 104 + 54, 3)
