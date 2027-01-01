"""Inputs, files and failure modes that broke 0.1."""

import gzip
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agvm import MemoryFormatError, encode_image, load_memory, render_memory, save_memory
from agvm.cli import main
from agvm.frame import FrameTransform, build_grid
from agvm.images import load_image_rgb
from agvm.memory import Memory
from agvm.render import render_rgbd
from agvm.rgbd import load_depth

REPO = Path(__file__).resolve().parent.parent
LEGACY = REPO / "memories"


# -- images -------------------------------------------------------------------

def test_exif_rotation_is_applied(tmp_path):
    im = Image.fromarray(np.zeros((40, 80, 3), np.uint8))
    exif = im.getexif()
    exif[274] = 6
    im.save(tmp_path / "phone.jpg", exif=exif)
    assert load_image_rgb(tmp_path / "phone.jpg").shape == (80, 40, 3)


def test_transparency_becomes_background_not_black(tmp_path):
    a = np.zeros((8, 8, 4), np.uint8)
    a[2:4, 2:4] = [255, 0, 0, 255]
    Image.fromarray(a).save(tmp_path / "t.png")
    rgb = load_image_rgb(tmp_path / "t.png")
    assert rgb[0, 0].tolist() == [255, 255, 255] and rgb[2, 2].tolist() == [255, 0, 0]
    assert load_image_rgb(a, background=(0, 0, 255))[0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize("array", [
    np.full((20, 30), 128, np.uint8), np.full((20, 30, 1), 128, np.uint8),
    np.full((20, 30, 4), 128, np.uint8), np.full((20, 30), 32896, np.uint16),
    np.full((20, 30, 3), 0.5), np.full((20, 30, 3), 0.5, np.float32), np.ones((20, 30), bool)])
def test_array_kinds(array):
    m = encode_image(array, detail="sketch")
    assert m.metrics["source_size"] == [30, 20] and m.metrics["psnr"] > 30


def test_sixteen_bit_png(tmp_path):
    Image.fromarray(np.full((8, 8), 32768, np.uint16)).save(tmp_path / "g.png")
    assert abs(int(load_image_rgb(tmp_path / "g.png")[0, 0, 0]) - 128) <= 1


@pytest.mark.parametrize("array", [
    np.zeros((4, 4, 5)), np.zeros((0, 4, 3)), np.full((4, 4, 3), 7.0), np.full((4, 4), np.nan)])
def test_unusable_arrays(array):
    with pytest.raises(ValueError):
        load_image_rgb(array)


@pytest.mark.parametrize("shape", [(1, 1), (1, 40), (3, 200), (200, 3)])
def test_extreme_shapes(shape):
    img = np.random.default_rng(0).random(shape + (3,))
    m = encode_image(img, detail="sketch")
    assert render_memory(m, shape[::-1]).shape == shape + (3,)


# -- depth ----------------------------------------------------------------------

def test_depth_arrays_use_their_dtype_range():
    """0.1 divided 16-bit arrays by 255 and saturated them."""
    assert load_depth(np.array([[0, 65535]], np.uint16)).tolist() == [[-1, 1]]
    assert load_depth(np.array([[0, 255]], np.uint8)).tolist() == [[-1, 1]]
    assert load_depth(np.array([[0, 1]], np.uint8))[0, 1] < -0.99
    assert load_depth(np.array([[0.0, 0.5]])).tolist() == [[0.0, 0.5]]
    with pytest.raises(ValueError):
        load_depth(np.array([[0.0, 5.0]]))


def _nested_blob(transform):
    m = Memory(root_id="", nodes={}, dims=3)
    b = m.new_node("gaussian_blob_3d", params={"center": [0, 0, 0.1], "sigma_x": 0.1, "sigma_y": 0.1,
                                               "sigma_z": 0.1, "color": [1, 1, 1]}).id
    m.root_id = m.new_node("composition", children=[b], frame_transform=transform).id
    return m


def test_3d_rendering_applies_parent_transforms():
    rgb, z = render_rgbd(_nested_blob({"translate": [0.5, 0.0], "translate_z": 0.2, "scale_z": 2.0}),
                         (64, 64))
    row, col = np.unravel_index(rgb[..., 0].argmax(), (64, 64))
    assert abs(col - 47.5) <= 1 and abs(row - 31.5) <= 1
    assert z[row, col] == pytest.approx(0.2 + 2.0 * 0.1)


def test_transform_order_is_as_documented():
    ft = FrameTransform(translate=(0.3, -0.1), scale=(2.0, 0.5), rotate=0.7)
    p = np.array([0.4, -0.6])
    R = np.array([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])
    parent = np.array([0.3, -0.1]) + R @ (np.array([2.0, 0.5]) * p)
    assert np.allclose(ft.to_local(*parent), p)


def test_uncovered_pixels_render_black():
    m = _nested_blob(None)
    m.dims = 2
    for n in m.nodes.values():
        if n.type == "gaussian_blob_3d":
            n.type, n.params["center"] = "gaussian_blob", [0, 0]
    img = render_memory(m, (32, 32))
    assert img[0, 0].max() == 0 and img[16, 16].min() > 200


# -- files ------------------------------------------------------------------------

def _strict(text):
    def refuse(token):
        raise AssertionError(f"non-standard JSON token {token}")
    return json.loads(text, parse_constant=refuse)


def test_perfect_fit_is_valid_json(tmp_path):
    m = encode_image(np.zeros((16, 16, 3), np.uint8))
    assert m.metrics["psnr"] == math.inf
    path = save_memory(m, tmp_path / "m.json")
    assert _strict(Path(path).read_text())["metrics"]["psnr"] is None
    assert load_memory(path).metrics["psnr"] is None


@pytest.mark.parametrize("text", [
    "", "nonsense", "[]", "{}", '{"root_id": "a", "nodes": []}',
    '{"root_id": "a", "nodes": {}}',
    '{"root_id": "a", "nodes": {"a": {"type": "composition", "children": ["b"]}}}',
    '{"root_id": "a", "nodes": {"a": {"type": "composition", "children": ["a"]}}}',
    '{"root_id": "a", "nodes": {"a": {"params": {}}}}',
    '{"schema_version": 99, "root_id": "a", "nodes": {"a": {"type": "constant_color"}}}'])
def test_broken_files_give_one_clear_error(tmp_path, text):
    p = tmp_path / "bad.json"
    p.write_text(text)
    with pytest.raises(MemoryFormatError, match="bad.json"):
        load_memory(p)


GRAY = {"type": "constant_color", "params": {"rgb": [0.5, 0.5, 0.5]}}


def _nested(levels, times):
    nodes = {f"n{i}": {"type": "composition", "children": [f"n{i + 1}"] * times} for i in range(levels)}
    return {**nodes, f"n{levels}": GRAY}


@pytest.mark.parametrize("nodes, words", [
    (_nested(24, 2), "too much to draw"),          # under 2 KB, but 16 million draws
    (_nested(5000, 1), "too much to draw"),
    ({"n0": {"type": "teapot"}}, "teapot"),
    ({"n0": {"type": "ellipse"}}, "cannot be drawn"),
    ({"n0": {"type": "constant_color", "params": {"rgb": [math.nan, 0, 0]}}}, "finite"),
    ({"n0": {"type": "constant_color", "params": {"rgb": [1, 0]}}}, "cannot be drawn"),
], ids=["doubling", "deep", "unknown", "incomplete", "nan", "short color"])
def test_files_that_cannot_be_drawn_are_refused_at_once(tmp_path, nodes, words):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"schema_version": 3, "root_id": "n0", "nodes": nodes}))
    with pytest.raises(MemoryFormatError, match=words):
        load_memory(p)


def test_packed_files_are_limited_and_checked(tmp_path, monkeypatch):
    p = tmp_path / "bad.json.gz"
    monkeypatch.setattr("agvm.io.MAX_BYTES", 1000)
    p.write_bytes(gzip.compress(b" " * 5000))
    with pytest.raises(MemoryFormatError, match="unpacked"):
        load_memory(p)
    p.write_bytes(gzip.compress(b"{}" * 400)[:12] + b"\xff" * 40)
    with pytest.raises(MemoryFormatError, match="bad.json.gz"):
        load_memory(p)


def test_a_huge_stated_size_is_not_used_without_asking(tmp_path, capsys):
    p = tmp_path / "m.json"
    metrics = {"source_size": [60000, 60000]}
    p.write_text(json.dumps({"root_id": "n0", "nodes": {"n0": GRAY}, "metrics": metrics}))
    out = str(tmp_path / "o.png")
    assert main(["render", str(p), "-o", out]) and "--size" in capsys.readouterr().err
    assert not main(["render", str(p), "-o", out, "--size", "20x10"])


def test_failed_save_leaves_the_old_file(tmp_path, monkeypatch):
    p = tmp_path / "m.json"
    save_memory(encode_image(np.zeros((8, 8, 3), np.uint8)), p)
    before = p.read_bytes()
    monkeypatch.setattr("agvm.io.os.replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        save_memory(encode_image(np.ones((8, 8, 3), np.uint8)), p)
    assert p.read_bytes() == before and [f.name for f in tmp_path.iterdir()] == ["m.json"]


@pytest.mark.parametrize("path", sorted(LEGACY.glob("*.json")), ids=lambda p: p.stem)
def test_memories_written_by_0_1_still_load_and_render(path):
    m = load_memory(path)
    img = render_memory(m, (128, 128))
    source = REPO / "agvm" / "sample_images" / (path.stem + ".png")
    if source.exists():
        target = np.asarray(Image.open(source).convert("RGB").resize((128, 128), Image.BOX))
        err = float(np.mean((target / 255.0 - img / 255.0) ** 2))
        assert err < json.loads(path.read_text())["metrics"]["mse"] + 0.002


# -- command line --------------------------------------------------------------------

@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Y = build_grid(60, 40)[1]
    Image.fromarray(np.where((Y > 0)[..., None], 200, 40).repeat(3, 2).astype(np.uint8)).save("a.png")
    (tmp_path / "text.png").write_text("not an image")
    (tmp_path / "bad.json").write_text("{}")
    return tmp_path


@pytest.mark.parametrize("argv", [
    ["encode", "missing.png"], ["encode", "text.png"], ["render", "missing.json"],
    ["render", "bad.json"], ["compare", "a.png", "bad.json"], ["decay", "bad.json"],
    ["recall", "--dir", "nowhere"], ["gallery", "--samples", "nowhere"],
    ["validate", "--samples", "nowhere"], ["forget", "a.png", "-o", "x.mp4", "--frames", "2"]])
def test_user_mistakes_print_one_line(workdir, capsys, argv):
    assert main(argv) == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith("agvm: error: ") and "\n" not in err


@pytest.mark.parametrize("argv", [
    ["render", "m.json", "--size", "100"], ["render", "m.json", "--size", "0x5"],
    ["render", "m.json", "--size", "999999x10"], ["decay", "m.json", "--level", "9"],
    ["decay", "m.json", "--strength", "nan"], ["encode", "a.png", "--shapes", "-4"], []])
def test_bad_options_are_usage_errors(workdir, argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_full_command_line_session(workdir, capsys):
    assert main(["encode", "a.png", "-o", "m.json.gz", "--detail", "sketch"]) == 0
    assert main(["render", "m.json.gz", "--size", "30x20"]) == 0
    assert Image.open("m.recon.png").size == (30, 20)
    assert main(["update", "m.json.gz", "--node", "root", "--concept", "horizon"]) == 0
    assert main(["update", "m.json.gz", "--node", "zzz", "--concept", "x"]) == 2
    assert main(["decay", "m.json.gz", "--strength", "1"]) == 0
    assert load_memory("m.decay1.json").nodes
    assert main(["summary", "m.json.gz"]) == 0
    assert main(["inspect", "m.json.gz", "--max-nodes", "2"]) == 0
    capsys.readouterr()
    assert main(["compare", "a.png", "m.json.gz"]) == 0
    assert _strict(capsys.readouterr().out)["ssim"] > 0.95


@pytest.mark.parametrize("name,count", [("f.gif", 6), ("f.webp", 6), ("f.png", 1)])
def test_forget_writes_pictures(workdir, name, count):
    assert main(["forget", "a.png", "-o", name, "--frames", "4", "--detail", "sketch"]) == 0
    im = Image.open(name)
    assert im.width > 0 and (name.endswith("png") or getattr(im, "n_frames", 1) <= count)


def test_validate_and_gallery_need_no_checkout(tmp_path):
    """0.1 crashed here because the samples were not installed."""
    run = subprocess.run([sys.executable, "-m", "agvm", "validate"], cwd=tmp_path,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "12_periodic_dot_grid.png" in run.stdout
    assert list(tmp_path.iterdir()) == []          # and it leaves nothing behind
