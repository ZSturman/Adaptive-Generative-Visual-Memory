"""Canonicalization and structural hashing for shared-node DAGs.

Phase 3 lets a single perceptual node be referenced from multiple parents.
For two nodes to be eligible for *sharing* we need a way to decide whether
their generative content is "the same up to placement". The placement is
factored out into a :class:`agvm.frame.FrameTransform` that wraps the
shared node so each occurrence keeps its own location while the
underlying parameters are stored once.

This module exposes:

* :func:`canonicalize_params` — strip positional information from a
  primitive's params and return ``(canonical_params, frame_transform)``.
  Re-applying ``frame_transform`` to a node carrying ``canonical_params``
  must reproduce the original node's pixels (within float tolerance).
* :func:`structural_hash` — stable hash of ``(type, canonical_params)``
  with quantized floats; safe for grouping but never trusted alone.
* :func:`subtree_hash` — Merkle-style post-order hash combining a node's
  structural hash with its children's subtree hashes. This is what the
  encoder share-pass uses to detect repeated sub-DAGs.

The canonicalization is intentionally per-primitive and conservative.
Placed shapes and ``radial_gradient`` have a non-trivial placement
extraction; every other primitive's canonical
form is identical to its raw params (modulo quantization). Future
phases can expand this without changing the share-pass plumbing.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

from .memory import Memory


# Quantization precision for floats inside the structural hash.
_FLOAT_PRECISION = 1e-3


def _q(x: float) -> float:
    """Quantize a scalar to the documented precision and round to plain float."""
    return round(float(x) / _FLOAT_PRECISION) * _FLOAT_PRECISION


def _q_color(c) -> List[float]:
    return [_q(v) for v in c]


def canonicalize_params(
    type_: str, params: Dict[str, Any]
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Return ``(canonical_params, frame_transform_dict)``.

    ``frame_transform_dict`` is ``None`` when no placement is extracted
    (i.e. the canonical params already equal the input params). When
    non-None it is a serialized :class:`FrameTransform` that, applied to
    a node carrying the canonical params, reproduces the original.

    Only primitives with an obvious "center" or "offset" parameter get
    placement extraction. Everything else returns ``(params, None)``.
    """
    if type_ == "triangle":
        pts = params["points"]
        cx = sum(p[0] for p in pts) / 3.0
        cy = sum(p[1] for p in pts) / 3.0
        cp = dict(params)
        cp["points"] = [[float(p[0]) - cx, float(p[1]) - cy] for p in pts]
        return cp, {"translate": [float(cx), float(cy)], "scale": [1.0, 1.0], "rotate": 0.0}
    if type_ in ("gaussian_blob", "ellipse", "rectangle"):
        cx, cy = params["center"]
        cp = dict(params)
        cp["center"] = [0.0, 0.0]
        ft = {"translate": [float(cx), float(cy)],
              "scale": [1.0, 1.0], "rotate": 0.0}
        return cp, ft
    if type_ == "radial_gradient":
        cx, cy = params["center"]
        cp = dict(params)
        cp["center"] = [0.0, 0.0]
        ft = {"translate": [float(cx), float(cy)],
              "scale": [1.0, 1.0], "rotate": 0.0}
        return cp, ft
    # Default: no placement extraction; canonical = input.
    return dict(params), None


def _quantize_for_hash(value: Any) -> Any:
    """Recursively quantize numbers (including those nested in lists/dicts)
    so float jitter does not break structural-hash equality."""
    if isinstance(value, float):
        return _q(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, list):
        return [_quantize_for_hash(v) for v in value]
    if isinstance(value, tuple):
        return [_quantize_for_hash(v) for v in value]
    if isinstance(value, dict):
        return {k: _quantize_for_hash(v) for k, v in sorted(value.items())}
    return value


def structural_hash(type_: str, canonical_params: Dict[str, Any]) -> str:
    """Stable hash of ``(type, quantized canonical params)``.

    Identical canonical params under the same primitive type produce the
    same hash; different params almost always produce different hashes.
    Always re-verify equality after a hash hit before merging — the hash
    is a *bucketing* aid, never a proof of equivalence.
    """
    payload = {
        "type": type_,
        "params": _quantize_for_hash(canonical_params),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def subtree_hash(memory: Memory, node_id: str) -> str:
    """Post-order Merkle hash of the canonical subtree rooted at ``node_id``.

    Two subtrees with the same hash are *candidates* for sharing; the
    caller must still re-verify equivalence (params and child structure)
    before merging.

    The hash deliberately does NOT include the node's own
    ``frame_transform`` — placement is the thing we want to factor out.
    """
    cache: Dict[str, str] = {}
    return _walk_subtree_hash(memory, node_id, cache)


def _walk_subtree_hash(memory: Memory, nid: str, cache: Dict[str, str]) -> str:
    if nid in cache:
        return cache[nid]
    node = memory.nodes[nid]
    cparams, _ft = canonicalize_params(node.type, node.params)
    self_hash = structural_hash(node.type, cparams)
    child_hashes: List[str] = []
    for c in node.children:
        if c in memory.nodes:
            child_hashes.append(_walk_subtree_hash(memory, c, cache))
        else:
            child_hashes.append("__missing__")
    payload = json.dumps(
        {"self": self_hash, "children": child_hashes},
        sort_keys=True, separators=(",", ":"),
    )
    h = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    cache[nid] = h
    return h


def subtree_size(memory: Memory, node_id: str) -> int:
    """Count the number of nodes in the subtree rooted at ``node_id``
    (each unique reachable node counted once)."""
    seen: set = set()
    stack = [node_id]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in memory.nodes:
            continue
        seen.add(nid)
        for c in memory.nodes[nid].children:
            stack.append(c)
    return len(seen)


def subtree_complexity(memory: Memory, node_id: str) -> int:
    """Sum ``Node.complexity`` over the subtree rooted at ``node_id``,
    counting each unique reachable node once."""
    seen: set = set()
    total = 0
    stack = [node_id]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in memory.nodes:
            continue
        seen.add(nid)
        total += int(memory.nodes[nid].complexity)
        for c in memory.nodes[nid].children:
            stack.append(c)
    return total
