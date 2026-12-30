"""CLI smoke tests."""

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def _run(args, cwd=REPO):
    return subprocess.run(
        [sys.executable, "-m", "agvm", *args],
        cwd=cwd, capture_output=True, text=True, check=False,
    )


def test_cli_encode_render_compare_summary_decay_update(tmp_path):
    sample = os.path.join(REPO, "agvm", "sample_images", "01_horizontal_split_blue_green.png")
    mem_path = tmp_path / "m.json"

    r = _run(["encode", sample, "-o", str(mem_path)])
    assert r.returncode == 0, r.stderr
    assert mem_path.exists()

    out_png = tmp_path / "r.png"
    r = _run(["render", str(mem_path), "-o", str(out_png), "--size", "64x64"])
    assert r.returncode == 0, r.stderr
    assert out_png.exists()

    diff_png = tmp_path / "d.png"
    r = _run(["compare", sample, str(mem_path), "-o", str(diff_png)])
    assert r.returncode == 0, r.stderr
    metrics = json.loads(r.stdout)
    assert "mse" in metrics and metrics["mse"] < 0.005
    assert diff_png.exists()

    r = _run(["summary", str(mem_path)])
    assert r.returncode == 0, r.stderr
    assert "node_count" in r.stdout

    decay_path = tmp_path / "d.json"
    r = _run(["decay", str(mem_path), "--level", "1", "-o", str(decay_path)])
    assert r.returncode == 0, r.stderr
    assert decay_path.exists()

    # update needs a parent and evidence ids
    blob = json.loads(mem_path.read_text())
    parent = blob["root_id"]
    evidence = blob["nodes"][parent]["children"] or [parent]
    r = _run(["update", str(mem_path), "--node", parent,
              "--concept", "split_concept",
              "--evidence", ",".join(evidence)])
    assert r.returncode == 0, r.stderr
    blob2 = json.loads(mem_path.read_text())
    interp_nodes = [n for n in blob2["nodes"].values() if n["type"] == "interpretation"]
    assert len(interp_nodes) == 1
    assert interp_nodes[0]["params"]["concept"] == "split_concept"


def test_cli_recall_lists(tmp_path):
    sample = os.path.join(REPO, "agvm", "sample_images", "03_checkerboard_8x8.png")
    mem_path = tmp_path / "c.json"
    r = _run(["encode", sample, "-o", str(mem_path)])
    assert r.returncode == 0, r.stderr
    r = _run(["recall", "--dir", str(tmp_path)])
    assert r.returncode == 0, r.stderr
    listing = json.loads(r.stdout)
    assert len(listing) == 1


def test_cli_inspect(tmp_path):
    sample = os.path.join(REPO, "agvm", "sample_images", "01_horizontal_split_blue_green.png")
    mem_path = tmp_path / "m.json"
    r = _run(["encode", sample, "-o", str(mem_path)])
    assert r.returncode == 0, r.stderr

    diagram = tmp_path / "tree.png"
    r = _run(["inspect", str(mem_path), "-o", str(diagram)])
    assert r.returncode == 0, r.stderr
    assert diagram.exists() and diagram.stat().st_size > 0


def test_cli_gallery(tmp_path):
    # Build a tiny samples dir + memories dir on the fly.
    samples = tmp_path / "samples"
    mems = tmp_path / "mems"
    samples.mkdir()
    mems.mkdir()
    src_dir = os.path.join(REPO, "agvm", "sample_images")
    chosen = ("01_horizontal_split_blue_green.png", "05_linear_gradient_left_right.png")
    for name in chosen:
        (samples / name).write_bytes((open(os.path.join(src_dir, name), "rb").read()))
        r = _run(["encode", str(samples / name),
                  "-o", str(mems / (os.path.splitext(name)[0] + ".json"))])
        assert r.returncode == 0, r.stderr

    out = tmp_path / "gallery.png"
    r = _run(["gallery", "--samples", str(samples), "--memories", str(mems),
              "-o", str(out), "--cell", "48"])
    assert r.returncode == 0, r.stderr
    assert out.exists() and out.stat().st_size > 0


def test_cli_recall_with_concepts(tmp_path):
    sample = os.path.join(REPO, "agvm", "sample_images", "07_tree_like_nested_scene.png")
    mem_path = tmp_path / "m.json"
    r = _run(["encode", sample, "-o", str(mem_path)])
    assert r.returncode == 0, r.stderr
    blob = json.loads(mem_path.read_text())
    parent = blob["root_id"]
    evidence = blob["nodes"][parent]["children"][:1] or [parent]
    r = _run(["update", str(mem_path), "--node", parent,
              "--concept", "tree_like",
              "--evidence", ",".join(evidence)])
    assert r.returncode == 0, r.stderr

    r = _run(["recall", "--dir", str(tmp_path), "--with-concepts"])
    assert r.returncode == 0, r.stderr
    listing = json.loads(r.stdout)
    assert len(listing) == 1
    assert listing[0]["concepts"] == ["tree_like"]


@pytest.mark.parametrize("false_alarm", [True, False])
def test_only_false_matmul_warnings_are_hidden(monkeypatch, false_alarm):
    import warnings

    from agvm import cli

    class Fake:
        def __matmul__(self, other):
            if false_alarm:
                warnings.warn("overflow encountered in matmul", RuntimeWarning)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with monkeypatch.context() as m:
            m.setattr(cli.np, "ones", lambda *a: Fake())
            cli._quiet_false_warnings()
        for text, module in (("overflow encountered in matmul", "agvm.shapefit"),
                             ("overflow encountered in matmul", "elsewhere"),
                             ("overflow encountered in exp", "agvm.shapefit")):
            warnings.warn_explicit(text, RuntimeWarning, "x.py", 1, module)
    assert len(seen) == (2 if false_alarm else 3)
