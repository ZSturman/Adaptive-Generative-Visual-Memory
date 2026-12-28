"""Share pass: store repeated sub-structures once.

Nodes whose canonical (placement-free) form matches are merged into one
representative, and each occurrence becomes a thin ``composition`` wrapper
carrying its own transform. Exact repeats are merged in pairs; shape layers
that are merely *similar* are merged when at least three of them agree.
A merge is kept only if ``added error <= saved complexity * lam``.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import numpy as np

from .canonical import canonicalize_params, subtree_hash, subtree_size
from .frame import build_grid
from .images import resize_rgb
from .memory import Memory
from .primitives import BASE_COMPLEXITY
from .render import render_float
from .shapes import SHAPE_KINDS

_SIMILAR_MIN = 3


def _feature(type_: str, params: Dict[str, Any]) -> np.ndarray:
    """Canonical shape parameters scaled so that 1.0 means "too different"."""
    cp, _ = canonicalize_params(type_, params)
    color = np.asarray(cp["color"], dtype=float) / 0.08
    alpha = [float(cp.get("alpha", 1.0)) / 0.05]
    if type_ == "triangle":
        pts = np.asarray(cp["points"], dtype=float).ravel()
        return np.concatenate([pts / (0.15 * max(np.ptp(pts), 1e-6)), color, alpha])
    a, b = (cp["sigma_x"], cp["sigma_y"]) if type_ == "gaussian_blob" else cp["radii"]
    th = float(cp.get("rotate", 0.0)) % np.pi
    elongation = abs(np.log(a / b))
    return np.concatenate([[np.log(a) / 0.15, np.log(b) / 0.15,
                            np.cos(2 * th) * elongation / 0.3,
                            np.sin(2 * th) * elongation / 0.3], color, alpha])


def _average(type_: str, all_params: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(all_params[0])
    for key, val in out.items():
        if key == "rotate":
            continue
        mean = np.mean([np.asarray(p[key], dtype=float) for p in all_params], axis=0)
        out[key] = np.round(mean, 4).tolist()
    return out


def _groups(memory: Memory, max_subtree_size: int) -> List[Tuple[bool, List[str]]]:
    parents = memory.parent_index()
    eligible = [nid for nid, n in memory.nodes.items()
                if nid != memory.root_id and n.type != "interpretation" and parents[nid]
                and subtree_size(memory, nid) <= max_subtree_size]
    exact: Dict[Tuple[str, str], List[str]] = {}
    for nid in eligible:
        exact.setdefault((memory.nodes[nid].type, subtree_hash(memory, nid)), []).append(nid)
    # Merging a lone constant color saves nothing: the wrapper costs as much.
    out = [(True, ids) for ids in exact.values()
           if len(ids) >= 2 and sum(memory.nodes[ids[0]].complexity for _ in ids) > len(ids) + 1]
    for kind in SHAPE_KINDS:
        rest = [nid for nid in eligible if memory.nodes[nid].type == kind
                and not memory.nodes[nid].frame_transform]
        feats = {nid: _feature(kind, memory.nodes[nid].params) for nid in rest}
        while rest:
            seed = rest.pop(0)
            near = [n for n in rest if np.abs(feats[n] - feats[seed]).max() < 1.0]
            if len(near) + 1 >= _SIMILAR_MIN:
                out.append((False, [seed] + near))
                rest = [n for n in rest if n not in near]
    return sorted(out, key=lambda g: (-len(g[1]), g[1][0]))


def share_pass(memory: Memory, target: np.ndarray, lam: float = 1e-4,
               max_subtree_size: int = 8) -> Dict[str, int]:
    """Merge repeated sub-graphs of ``memory`` in place; returns a summary."""
    h, w = target.shape[:2]
    if max(h, w) > 128:
        s = 128.0 / max(h, w)
        w, h = max(8, round(w * s)), max(8, round(h * s))
        target = resize_rgb((np.clip(target, 0, 1) * 255 + 0.5).astype(np.uint8), w, h)
    X, Y = build_grid(w, h)

    def error() -> float:
        return float(np.mean((target - render_float(memory, X, Y)) ** 2))

    summary = {"groups": 0, "merges": 0, "complexity_saved": 0}
    groups = _groups(memory, max_subtree_size)
    if not groups:
        return summary
    before_mse, before_c = error(), memory.total_complexity()
    for exact, members in groups:
        members = [m for m in members if m in memory.nodes]
        if len(members) < (2 if exact else _SIMILAR_MIN):
            continue
        type_ = memory.nodes[members[0]].type
        backup = copy.deepcopy(memory.nodes)
        canon = {m: canonicalize_params(type_, memory.nodes[m].params) for m in members}
        rep = next((m for m in members if canon[m][1] is None), members[0])
        params = canon[rep][0] if exact else _average(type_, [canon[m][0] for m in members])
        memory.nodes[rep].params = dict(params)
        parents = memory.parent_index()
        for m in members:
            for pid in dict.fromkeys(parents[m]):
                parent = memory.nodes[pid]
                for slot, cid in enumerate(parent.children):
                    if cid != m or (m == rep and canon[m][1] is None):
                        continue
                    parent.children[slot] = memory.new_node(
                        "composition", children=[rep], frame_transform=canon[m][1],
                        complexity=BASE_COMPLEXITY["composition"]).id
        _drop_unreachable(memory)
        after_mse, after_c = error(), memory.total_complexity()
        saved = before_c - after_c
        if saved <= 0 or after_mse - before_mse > saved * lam + 1e-12:
            memory.nodes = backup
            continue
        summary["groups"] += 1
        summary["merges"] += len(members) - 1
        summary["complexity_saved"] += int(saved)
        before_mse, before_c = after_mse, after_c
    return summary


def _drop_unreachable(memory: Memory) -> None:
    seen, stack = set(), [memory.root_id]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in memory.nodes:
            continue
        seen.add(nid)
        n = memory.nodes[nid]
        stack.extend((*n.children, *n.interpretations, *n.evidence))
    for nid in list(memory.nodes):
        if nid not in seen:
            del memory.nodes[nid]
