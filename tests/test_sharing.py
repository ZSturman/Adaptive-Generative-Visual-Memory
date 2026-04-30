"""Phase 3: shared-node DAG (reusable local sub-structures).

Tests cover:

* hand-built memory with one ``gaussian_blob`` shared via two
  ``composition``-wrapper transforms — renders two distinct regions;
* round-trip ``save/load`` preserves the share;
* :func:`agvm.decay.apply_decay` correctly unshares before mutating
  (so the decayed memory is renderable, every parent sees the right
  per-occurrence simplification);
* :func:`agvm.canonical.canonicalize_params` is exact for the
  canonicalized primitives (re-applying the transform reproduces the
  original render);
* the encoder's share pass collapses literally repeated blobs in a
  synthetic image into a single shared node.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from agvm import canonical, decay
from agvm.encoder import encode_image
from agvm.frame import build_grid
from agvm.io import load_memory, save_memory
from agvm.memory import Memory, Node
from agvm.primitives import BASE_COMPLEXITY
from agvm.recall import summarize, validate
from agvm.render import render_memory


# ---------------------------------------------------------------------------
# helpers


def _build_two_blob_dag(rgb=(0.9, 0.2, 0.2), sigma=0.12,
                        positions=((-0.4, 0.0), (0.4, 0.0))) -> Memory:
    """Hand-build a Memory with one canonical gaussian_blob shared under
    two composition wrappers, each carrying a different translate."""
    mem = Memory(root_id="root", nodes={})
    bg = Node(id="bg", type="constant_color",
              params={"rgb": [0.1, 0.1, 0.15]},
              complexity=BASE_COMPLEXITY["constant_color"])
    blob = Node(id="blob_canon", type="gaussian_blob",
                params={"center": [0.0, 0.0], "sigma_x": sigma, "sigma_y": sigma,
                        "color": list(rgb)},
                complexity=BASE_COMPLEXITY["gaussian_blob"])
    wrap_a = Node(id="wrap_a", type="composition",
                  children=["blob_canon"],
                  frame_transform={"translate": list(positions[0]),
                                   "scale": [1.0, 1.0], "rotate": 0.0},
                  complexity=BASE_COMPLEXITY["composition"])
    wrap_b = Node(id="wrap_b", type="composition",
                  children=["blob_canon"],
                  frame_transform={"translate": list(positions[1]),
                                   "scale": [1.0, 1.0], "rotate": 0.0},
                  complexity=BASE_COMPLEXITY["composition"])
    root = Node(id="root", type="composition",
                children=["bg", "wrap_a", "wrap_b"],
                complexity=BASE_COMPLEXITY["composition"])
    for n in (bg, blob, wrap_a, wrap_b, root):
        mem.add(n)
    return mem


# ---------------------------------------------------------------------------
# 1. structural correctness


def test_shared_node_dag_validates():
    mem = _build_two_blob_dag()
    issues = validate(mem)
    assert issues == [], issues


def test_shared_node_ref_count_and_summary():
    mem = _build_two_blob_dag()
    assert mem.ref_count("blob_canon") == 2
    assert mem.ref_count("bg") == 1
    s = summarize(mem)
    assert s["shared_nodes"] == 1
    assert s["max_ref_count"] == 2
    # node_count stays the unique-node count.
    assert s["node_count"] == 5


def test_total_complexity_counts_shared_node_once():
    mem = _build_two_blob_dag()
    expected = (BASE_COMPLEXITY["constant_color"]
                + BASE_COMPLEXITY["gaussian_blob"]
                + 3 * BASE_COMPLEXITY["composition"])
    assert mem.total_complexity() == expected


# ---------------------------------------------------------------------------
# 2. rendering — same node, two distinct regions


def test_shared_blob_renders_two_distinct_regions():
    mem = _build_two_blob_dag()
    img = render_memory(mem, size=(128, 128))
    H, W = img.shape[:2]
    # The two blob centers are at x = -0.4 and x = +0.4 in relative
    # coordinates, i.e. roughly at columns 0.3*W and 0.7*W.
    left_col = int(0.3 * W)
    right_col = int(0.7 * W)
    mid_row = H // 2
    edge_col = 0
    left_red = img[mid_row, left_col, 0]
    right_red = img[mid_row, right_col, 0]
    edge_red = img[mid_row, edge_col, 0]
    assert left_red > 150, f"left blob should be bright red, got {left_red}"
    assert right_red > 150, f"right blob should be bright red, got {right_red}"
    assert edge_red < 60, f"edge should show background, got {edge_red}"


# ---------------------------------------------------------------------------
# 3. round-trip preserves sharing


def test_save_load_preserves_shared_node():
    mem = _build_two_blob_dag()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shared.json")
        save_memory(mem, path)
        loaded = load_memory(path)
    assert loaded.ref_count("blob_canon") == 2
    assert summarize(loaded)["shared_nodes"] == 1
    # Pixel-equivalent render after round-trip.
    a = render_memory(mem, size=(64, 64))
    b = render_memory(loaded, size=(64, 64))
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# 4. decay safely unshares


def test_decay_unshares_then_simplifies():
    mem = _build_two_blob_dag()
    # Level 2 (palette quantize) edits per-node colors. If shared, both
    # occurrences would mutate together; the unshare pass keeps each
    # occurrence independently simplifiable while the combined render
    # remains structurally correct.
    decayed = decay.apply_decay(mem, level=2)
    assert validate(decayed) == []
    # After decay, no node should be shared.
    assert summarize(decayed)["shared_nodes"] == 0
    # Render still produces two distinct red regions.
    img = render_memory(decayed, size=(64, 64))
    H, W = img.shape[:2]
    assert img[H // 2, int(0.3 * W), 0] > 100
    assert img[H // 2, int(0.7 * W), 0] > 100


# ---------------------------------------------------------------------------
# 5. canonicalization round-trip


def test_canonicalize_params_round_trip_for_blob():
    """Re-applying the extracted FrameTransform to the canonical params
    must reproduce the original render bit-for-bit."""
    from agvm.frame import FrameTransform
    from agvm.primitives import render_gaussian_blob

    original_params = {"center": [0.3, -0.2],
                       "sigma_x": 0.1, "sigma_y": 0.15,
                       "color": [0.8, 0.4, 0.1]}
    cparams, ft_dict = canonical.canonicalize_params(
        "gaussian_blob", original_params
    )
    assert cparams["center"] == [0.0, 0.0]
    ft = FrameTransform.from_dict(ft_dict)
    X, Y = build_grid(48, 48)
    Xl, Yl = ft.to_local(X, Y)

    class _Fake:
        params = original_params

    class _FakeC:
        params = cparams

    rgb_o, a_o = render_gaussian_blob(_Fake(), None, X, Y, lambda *a, **k: None)
    rgb_c, a_c = render_gaussian_blob(_FakeC(), None, Xl, Yl, lambda *a, **k: None)
    assert np.allclose(rgb_o, rgb_c, atol=1e-12)
    assert np.allclose(a_o, a_c, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. encoder share pass on a synthetic two-blob image


def _synth_two_blob_image(size: int = 96,
                          sigma: float = 0.12) -> np.ndarray:
    """Background + two identical Gaussian blobs at mirrored positions.

    Phase 2's encoder fits one blob via the residual mechanism, but two
    is beyond ``--max-residuals 1``. We instead bypass the encoder and
    construct a target where the share pass will recognize the
    repetition once we feed both blobs in via repeated residual fits.
    Because the encoder may pick only one residual blob, this test
    asserts only that *if* the encoder produces two blobs they share —
    and falls back to a hand-built memory check otherwise.
    """
    X, Y = build_grid(size, size)
    bg = np.full((size, size, 3), 0.15, dtype=np.float64)
    color = np.array([0.85, 0.25, 0.25])
    for cx, cy in ((-0.4, 0.0), (0.4, 0.0)):
        g = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma * sigma))
        bg = bg + g[..., None] * (color - bg)
    return (np.clip(bg, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def test_encoder_share_pass_collapses_identical_blobs():
    """Hand-built memory passed *through* the share pass collapses
    identical blobs into a single shared node and rewires the parents
    via composition wrappers. We invoke the share pass directly to keep
    the test deterministic (the top-down encoder may or may not reach
    two-blob scenarios depending on residual budget)."""
    from agvm.encoder import _share_pass

    # Build a memory with two distinct gaussian_blob nodes that share
    # canonical-form params (same color & sigma) but different centers.
    mem = Memory(root_id="root", nodes={})
    bg = Node(id="bg", type="constant_color",
              params={"rgb": [0.15, 0.15, 0.15]},
              complexity=BASE_COMPLEXITY["constant_color"])
    blob_a = Node(id="blob_a", type="gaussian_blob",
                  params={"center": [-0.4, 0.0], "sigma_x": 0.12,
                          "sigma_y": 0.12, "color": [0.85, 0.25, 0.25]},
                  complexity=BASE_COMPLEXITY["gaussian_blob"])
    blob_b = Node(id="blob_b", type="gaussian_blob",
                  params={"center": [0.4, 0.0], "sigma_x": 0.12,
                          "sigma_y": 0.12, "color": [0.85, 0.25, 0.25]},
                  complexity=BASE_COMPLEXITY["gaussian_blob"])
    root = Node(id="root", type="composition",
                children=["bg", "blob_a", "blob_b"],
                complexity=BASE_COMPLEXITY["composition"])
    for n in (bg, blob_a, blob_b, root):
        mem.add(n)

    before_complexity = mem.total_complexity()
    before_render = render_memory(mem, size=(64, 64))

    target = _synth_two_blob_image(96)
    # Render at target size for the MDL gate.
    target_full = target.astype(np.float64) / 255.0

    summary = _share_pass(mem, target_full, lam=1e-4)
    assert summary["merges"] >= 1, summary
    # Exactly one of the two blob ids should survive; the other is GC'd.
    surviving_blobs = [nid for nid, n in mem.nodes.items()
                       if n.type == "gaussian_blob"]
    assert len(surviving_blobs) == 1, surviving_blobs
    rep_id = surviving_blobs[0]
    # The surviving blob is shared (ref_count >= 2).
    assert mem.ref_count(rep_id) >= 2
    # Render is visually equivalent (identity canonicalization).
    after_render = render_memory(mem, size=(64, 64))
    assert np.allclose(before_render.astype(int),
                       after_render.astype(int), atol=2)
    # Complexity dropped.
    assert mem.total_complexity() < before_complexity
