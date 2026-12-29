"""Adaptive encoder: picture in, generative program out.

Encoding has two stages, selected by ``mode``:

* **structure** -- fit a small library of whole-region primitives
  (gradients, periodic patterns, thresholds, ...) and pick the best by
  ``MSE + lam * complexity``, recursing into threshold splits. This explains
  synthetic and graphic images very compactly.
* **shapes** -- greedily place ellipses, triangles, rectangles and soft
  blobs where the remaining error is largest, up to a budget set by
  ``detail``. This is what makes photographs recognisable.

``auto`` (the default) runs both: the structure becomes the bottom layer
and shapes are added only where they pay for themselves.

Nothing here is learned, and the encoder never emits semantic labels;
concept names are attached separately by :mod:`agvm.update`.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .compare import ssim
from .fitters import PRIMARY_FITTERS, Candidate, fit_low_freq_field, masked_mse
from .frame import build_grid
from .images import ImageLike, load_image_rgb, resize_rgb
from .memory import Memory
from .primitives import BASE_COMPLEXITY
from .render import render_float, render_node
from .rgbd import encode_rgbd  # noqa: F401  (re-exported)
from .shapefit import DETAIL_LEVELS, Canvas, Detail, Shape, fit_shapes, grid_size
from .shapes import SHAPE_KINDS, make_params
from .sharing import share_pass

MODES = ("auto", "structure", "shapes")
_METRIC_MAX_SIDE = 1024
_THRESHOLDS = ("axis_threshold", "line_threshold")


def _score(mse: float, complexity: int, lam: float) -> float:
    return mse + lam * complexity


def _rounded(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return value


def _commit_candidate(memory: Memory, cand: Candidate, mse: float) -> str:
    """Store a candidate (and a threshold's two constant halves)."""
    kids = [memory.new_node("constant_color", params={"rgb": _rounded(c)},
                            complexity=BASE_COMPLEXITY["constant_color"]).id
            for c in cand.child_colors]
    return memory.new_node(cand.type, params={k: _rounded(v) for k, v in cand.params.items()},
                           children=kids, complexity=cand.complexity, fit={"mse": mse}).id


def _commit_shape(memory: Memory, s: Shape) -> str:
    return memory.new_node(s.type, params=make_params(s.type, s.geo, s.color, s.alpha),
                           complexity=BASE_COMPLEXITY[s.type]).id


# ---------------------------------------------------------------------------
# structure stage


def _encode_region(memory: Memory, target, X, Y, mask, depth: int, max_depth: int,
                   lam: float, *, max_residual_layers: int = 1) -> Tuple[str, float, int]:
    """Encode the masked region; returns ``(node_id, mse, complexity)``."""
    ranked: List[Tuple[float, int, Candidate, float]] = []
    for order, fit in enumerate(PRIMARY_FITTERS + (fit_low_freq_field,)):
        cand = fit(target, X, Y, mask)
        if cand is None:
            continue
        m = masked_mse(target, cand.predicted, mask)
        cost = cand.complexity + len(cand.child_colors) * BASE_COMPLEXITY["constant_color"]
        ranked.append((_score(m, cost, lam), order, cand, m))
    ranked.sort(key=lambda t: t[:2])
    best_score, _, best, best_mse = ranked[0]

    # Refine the best split even when it is not the overall winner: a split
    # with structured halves can beat every single primitive.
    if depth < max_depth and mask.sum() > 200:
        split = next((r for r in ranked if r[2].type in _THRESHOLDS), None)
        if split is not None:
            refined = _refine_split(memory, target, X, Y, mask, split[2], depth, max_depth,
                                    lam, best_score, max_residual_layers)
            if refined is not None:
                return refined

    if max_residual_layers > 0 and best.type not in _THRESHOLDS:
        layered = _add_residual_blobs(memory, target, mask, best, best_mse, best_score,
                                      lam, max_residual_layers)
        if layered is not None:
            return layered
    cost = best.complexity + len(best.child_colors) * BASE_COMPLEXITY["constant_color"]
    return _commit_candidate(memory, best, best_mse), best_mse, cost


def _add_residual_blobs(memory, target, mask, base: Candidate, base_mse: float,
                        base_score: float, lam: float, limit: int):
    """Stack up to ``limit`` soft blobs on ``base``; each must cut the score by 5%."""
    weight = mask.astype(np.float64)
    half = (slice(None, None, 2),) * 2          # soft blobs need no fine grid
    small = (target[half], base.predicted[half], weight[half])
    if not small[2].any():
        return None
    blobs = fit_shapes(lambda _side: small, Detail(limit, lam, max(target.shape) // 2),
                       kinds=("gaussian_blob",))
    canvas = Canvas(target, base.predicted, weight, [])
    kept, score, mse = [], base_score, base_mse
    cost = base.complexity + BASE_COMPLEXITY["composition"]
    for b in blobs:
        canvas.paint(b)
        m = masked_mse(target, canvas.p.reshape(target.shape), mask)
        s = _score(m, cost + BASE_COMPLEXITY["gaussian_blob"], lam)
        if s >= score * 0.95:
            break
        kept.append(b)
        score, mse, cost = s, m, cost + BASE_COMPLEXITY["gaussian_blob"]
    if not kept:
        return None
    ids = [_commit_candidate(memory, base, base_mse)] + [_commit_shape(memory, b) for b in kept]
    root = memory.new_node("composition", children=ids, fit={"mse": mse},
                           complexity=BASE_COMPLEXITY["composition"])
    return root.id, mse, cost


def _refine_split(memory, target, X, Y, mask, cand: Candidate, depth, max_depth, lam,
                  baseline: float, max_residual_layers: int):
    """Re-encode both halves of a split; adopt only on a 5% better score."""
    p = cand.params
    if cand.type == "axis_threshold":
        side = (X if p["axis"] == "x" else Y) >= p["t"]
    else:
        side = (p["nx"] * X + p["ny"] * Y) >= p["c"]
    pos, neg = side & mask, ~side & mask
    if pos.sum() < 64 or neg.sum() < 64:
        return None
    parts, cost = [], BASE_COMPLEXITY[cand.type]
    pred = np.empty_like(target)
    for region in (pos, neg):
        scratch = Memory(root_id="", nodes={})
        scratch._next = memory._next        # ids stay distinct when the halves are joined
        rid, _, c = _encode_region(scratch, target, X, Y, region, depth + 1, max_depth, lam,
                                   max_residual_layers=max_residual_layers)
        memory._next = scratch._next
        rgb, _ = render_node(scratch, rid, X, Y)
        pred[region] = rgb[region]
        parts.append((scratch, rid))
        cost += c
    m = masked_mse(target, pred, mask)
    if _score(m, cost, lam) >= baseline * 0.95:
        return None
    for scratch, _ in parts:
        for node in scratch.nodes.values():
            memory.add(node)
    node = memory.new_node(cand.type, params={k: _rounded(v) for k, v in p.items()},
                           children=[rid for _, rid in parts],
                           complexity=BASE_COMPLEXITY[cand.type], fit={"mse": m})
    return node.id, m, cost


# ---------------------------------------------------------------------------
# public API


def resolve_detail(detail: Union[str, Detail], shapes: Optional[int] = None) -> Detail:
    """Turn a detail name (plus an optional shape count) into settings."""
    if isinstance(detail, str):
        if detail not in DETAIL_LEVELS:
            raise ValueError(f"unknown detail {detail!r}; choose from {', '.join(DETAIL_LEVELS)}")
        detail = DETAIL_LEVELS[detail]
    if shapes is None:
        return detail
    if shapes < 0:
        raise ValueError("shapes must be >= 0")
    # Borrow the error demand of the nearest preset that allows this many.
    like = next((d for d in DETAIL_LEVELS.values() if d.shapes >= shapes),
                DETAIL_LEVELS["ultra"])
    return replace(like, shapes=shapes)


def encode_image(
    image: ImageLike,
    *,
    mode: str = "auto",
    detail: Union[str, Detail] = "medium",
    shapes: Optional[int] = None,
    kinds: Sequence[str] = SHAPE_KINDS,
    focus: float = 0.0,
    seed: int = 0,
    max_depth: int = 2,
    lam: float = 1e-4,
    fit_max_dim: int = 96,
    max_residual_layers: int = 1,
    share: bool = True,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Memory:
    """Encode an image (path, PIL image or array) into a :class:`Memory`.

    ``detail`` is a preset (``sketch`` ... ``ultra``) for the shape stage and
    ``shapes`` overrides its layer count. ``focus`` in ``[0, 1]`` shifts shape
    placement toward visually salient areas at the expense of overall error.
    ``max_depth``, ``lam``, ``fit_max_dim`` and ``max_residual_layers``
    control the structure stage. Output is deterministic for a given ``seed``.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(MODES)}")
    if not 0.0 <= focus <= 1.0:
        raise ValueError("focus must be between 0 and 1")
    if max_depth < 0 or max_residual_layers < 0 or fit_max_dim < 8:
        raise ValueError("max_depth and max_residual_layers must be >= 0, fit_max_dim >= 8")
    settings = resolve_detail(detail, shapes)
    rgb = load_image_rgb(image)
    source = os.path.basename(os.fspath(image)) if isinstance(image, (str, os.PathLike)) else None
    H, W = rgb.shape[:2]

    memory = Memory(root_id="", nodes={})
    side = min(max(W, H, 16), fit_max_dim)
    fw, fh = grid_size(W, H, side)
    target = resize_rgb(rgb, fw, fh)
    if mode == "shapes":
        mean = target.mean(axis=(0, 1))
        memory.root_id = memory.new_node("constant_color", params={"rgb": _rounded(mean.tolist())},
                                         complexity=BASE_COMPLEXITY["constant_color"]).id
    else:
        X, Y = build_grid(fw, fh)
        memory.root_id, _, _ = _encode_region(
            memory, target, X, Y, np.ones((fh, fw), dtype=bool), 0, max_depth, lam,
            max_residual_layers=max_residual_layers)

    if mode != "structure" and settings.shapes > 0:
        from .importance import saliency_map

        def views(long_side: int):
            w, h = grid_size(W, H, long_side)
            t = resize_rgb(rgb, w, h)
            weight = (1 - focus) + focus * saliency_map(t) if focus > 0 else None
            return t, render_float(memory, *build_grid(w, h)), weight

        placed = fit_shapes(views, settings, kinds=kinds, seed=seed, progress=progress)
        if placed:
            root = memory.nodes[memory.root_id]
            if root.type != "composition":
                root = memory.new_node("composition", children=[root.id],
                                       complexity=BASE_COMPLEXITY["composition"])
                memory.root_id = root.id
            root.children.extend(_commit_shape(memory, s) for s in placed)

    summary = share_pass(memory, target, lam=lam if mode == "structure" else settings.lam) \
        if share else None
    _renumber(memory)
    memory.metrics = _measure(memory, rgb)
    if summary is not None:
        memory.metrics["share"] = summary
    if source:
        memory.metrics["source"] = source
    memory.log("encode", source=source, mode=mode, shapes=settings.shapes, seed=seed,
               mse=memory.metrics["mse"], complexity=memory.total_complexity())
    return memory


def _measure(memory: Memory, rgb: np.ndarray) -> dict:
    H, W = rgb.shape[:2]
    s = min(1.0, _METRIC_MAX_SIDE / max(H, W))
    w, h = max(1, round(W * s)), max(1, round(H * s))
    target = resize_rgb(rgb, w, h)
    pred = render_float(memory, *build_grid(w, h))
    err = float(np.mean((target - pred) ** 2))
    return {
        "mse": err,
        "psnr": float("inf") if err <= 0 else float(-10.0 * np.log10(err)),
        "ssim": ssim(target, pred),
        "complexity_total": memory.total_complexity(),
        "node_count": len(memory.nodes),
        "shared_nodes": sum(len(p) >= 2 for p in memory.parent_index().values()),
        "source_size": [W, H],
    }


def _renumber(memory: Memory) -> None:
    """Give nodes short, reproducible ids in root-first order."""
    order: List[str] = []
    stack = [memory.root_id]
    while stack:
        nid = stack.pop()
        if nid in order:
            continue
        order.append(nid)
        stack.extend(reversed(memory.nodes[nid].children))
    names = {nid: f"n{i}" for i, nid in enumerate(order)}
    nodes = {}
    for nid in order:
        node = memory.nodes[nid]
        node.id = names[nid]
        node.children = [names[c] for c in node.children]
        nodes[node.id] = node
    memory.nodes, memory.root_id, memory._next = nodes, names[memory.root_id], len(order)
