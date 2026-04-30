"""Memory simplification ("forgetting").

``apply_decay(memory, level)`` returns a NEW memory in which detail has
been removed in an ordered, measurable way. Each level subsumes prior
levels:

* level 1 — drop ``residual_field`` and ``low_freq_field`` nodes
* level 2 — quantize per-leaf colors to a shared K-color palette
* level 3 — coarsen periodic structure (round frequencies down)
* level 4 — collapse compositions whose children are nearly identical
* level 5 — drop child branches whose color delta is below threshold
* level 6 — collapse the root to a single mean color (extreme decay)

Every level strictly reduces ``memory.total_complexity()`` (or leaves it
unchanged when nothing applies) and the result remains renderable.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

import numpy as np

from .memory import Memory, Node, new_id
from .primitives import BASE_COMPLEXITY


def _clone(memory: Memory) -> Memory:
    return Memory.from_dict(copy.deepcopy(memory.to_dict()))


def _unshare(memory: Memory) -> int:
    """Expand any shared sub-DAGs into per-parent copies so subsequent
    in-place decay mutations don't accidentally affect every parent.

    Walks the graph from the root, deep-copying each node the first
    encounter past one (giving the duplicates fresh ids and updating
    the parent edge that led us here). The result has ``ref_count <= 1``
    for every node. Returns the number of duplicate copies made.

    Sharing is a Phase-3 encoder concept; decay is "graceful forgetting"
    so deferring sharing across the boundary is the simplest safe
    semantics — every level can then mutate freely.
    """
    duplicates = 0
    visited: set = set()

    def walk(parent: Optional[Node], slot: int, nid: str) -> None:
        nonlocal duplicates
        if nid not in memory.nodes:
            return
        if nid in visited:
            # already owned by some other parent — clone for this one.
            original = memory.nodes[nid]
            new_n = Node(
                id=new_id(),
                type=original.type,
                params=copy.deepcopy(original.params),
                children=list(original.children),
                frame_transform=copy.deepcopy(original.frame_transform),
                interpretations=list(original.interpretations),
                evidence=list(original.evidence),
                complexity=original.complexity,
                fit=dict(original.fit),
            )
            memory.add(new_n)
            duplicates += 1
            assert parent is not None
            parent.children[slot] = new_n.id
            # Recurse into the new clone (its children still point at
            # shared subtrees that may need cloning too).
            for i, c in enumerate(list(new_n.children)):
                walk(new_n, i, c)
            return
        visited.add(nid)
        node = memory.nodes[nid]
        for i, c in enumerate(list(node.children)):
            walk(node, i, c)

    root = memory.nodes.get(memory.root_id)
    if root is None:
        return 0
    visited.add(memory.root_id)
    for i, c in enumerate(list(root.children)):
        walk(root, i, c)
    return duplicates


# --- level 1 ---------------------------------------------------------------

def _drop_low_detail_fields(memory: Memory) -> int:
    """Replace any low_freq_field / residual_field with its mean color."""
    n = 0
    for node in list(memory.nodes.values()):
        if node.type in ("low_freq_field", "residual_field"):
            values = np.asarray(node.params.get("values", []), dtype=np.float64)
            mean = values.reshape(-1, 3).mean(axis=0).tolist() if values.size else [0, 0, 0]
            node.type = "constant_color"
            node.params = {"rgb": mean}
            node.complexity = BASE_COMPLEXITY["constant_color"]
            n += 1
    return n


# --- level 2 ---------------------------------------------------------------

def _palette_quantize(memory: Memory, k: int = 4) -> int:
    """Snap every per-node color to one of K cluster centers (greedy k-means)."""
    colors: List[List[float]] = []
    holders: List[tuple] = []   # (node, key)
    for node in memory.nodes.values():
        for key, val in list(node.params.items()):
            if (isinstance(val, list) and len(val) == 3
                    and all(isinstance(v, (int, float)) for v in val)):
                colors.append(val)
                holders.append((node, key))
    if len(colors) <= k:
        return 0
    pts = np.asarray(colors, dtype=np.float64)
    # init via simple stride
    centers = pts[np.linspace(0, len(pts) - 1, k).astype(int)]
    for _ in range(10):
        d = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d.argmin(axis=1)
        for i in range(k):
            if (labels == i).any():
                centers[i] = pts[labels == i].mean(axis=0)
    d = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    labels = d.argmin(axis=1)
    n = 0
    for (node, key), lab in zip(holders, labels):
        new_val = centers[lab].tolist()
        if node.params[key] != new_val:
            node.params[key] = new_val
            n += 1
    return n


# --- level 3 ---------------------------------------------------------------

def _coarsen_periodic(memory: Memory) -> int:
    n = 0
    for node in memory.nodes.values():
        if node.type == "checkerboard":
            for k in ("fx", "fy"):
                f = float(node.params.get(k, 1))
                node.params[k] = max(1.0, np.floor(f / 2.0))
                n += 1
        elif node.type == "square_wave":
            f = float(node.params.get("frequency", 1))
            node.params["frequency"] = max(1.0, np.floor(f / 2.0))
            n += 1
        elif node.type == "dot_grid":
            sx, sy = node.params.get("spacing", [0.2, 0.2])
            node.params["spacing"] = [min(1.0, sx * 2.0), min(1.0, sy * 2.0)]
            n += 1
    return n


# --- level 4 ---------------------------------------------------------------

def _color_distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _collapse_uniform_thresholds(memory: Memory) -> int:
    """If both children of an axis/line threshold are nearly the same
    constant color, replace the threshold node with that constant."""
    n = 0
    for node in list(memory.nodes.values()):
        if node.type not in ("axis_threshold", "line_threshold"):
            continue
        if len(node.children) != 2:
            continue
        a = memory.nodes.get(node.children[0])
        b = memory.nodes.get(node.children[1])
        if not (a and b and a.type == "constant_color" and b.type == "constant_color"):
            continue
        if _color_distance(a.params["rgb"], b.params["rgb"]) < 0.05:
            mean = ((np.asarray(a.params["rgb"]) + np.asarray(b.params["rgb"])) / 2.0).tolist()
            node.type = "constant_color"
            node.params = {"rgb": mean}
            node.children = []
            node.complexity = BASE_COMPLEXITY["constant_color"]
            n += 1
    return n


# --- level 5 ---------------------------------------------------------------

def _drop_low_contribution_children(memory: Memory) -> int:
    """In compositions, drop blob/dot children whose color contrast vs.
    the layer below is small."""
    n = 0
    for node in memory.nodes.values():
        if node.type != "composition" or len(node.children) < 2:
            continue
        keep = [node.children[0]]
        prev_color = _node_mean_color(memory, node.children[0])
        for cid in node.children[1:]:
            color = _node_mean_color(memory, cid)
            if color is None or _color_distance(color, prev_color) < 0.08:
                n += 1
                continue
            keep.append(cid)
            prev_color = color
        node.children = keep
    return n


def _node_mean_color(memory: Memory, nid: str):
    node = memory.nodes.get(nid)
    if node is None:
        return None
    p = node.params
    if "rgb" in p:
        return np.asarray(p["rgb"])
    for key in ("color", "color_a", "color_center", "color_dot", "c0"):
        if key in p:
            return np.asarray(p[key])
    return None


# --- level 6 ---------------------------------------------------------------

def _collapse_to_constant(memory: Memory) -> int:
    root = memory.nodes[memory.root_id]
    color = _node_mean_color(memory, memory.root_id)
    if color is None:
        # walk children and average leaf colors
        leaves = []
        seen = set()
        stack = [memory.root_id]
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            seen.add(nid)
            node = memory.nodes[nid]
            stack.extend(node.children)
            c = _node_mean_color(memory, nid)
            if c is not None:
                leaves.append(c)
        color = np.mean(leaves, axis=0) if leaves else np.zeros(3)
    new_root = memory.new_node(
        "constant_color",
        params={"rgb": color.tolist()},
        complexity=BASE_COMPLEXITY["constant_color"],
    )
    memory.root_id = new_root.id
    return 1


# --- driver ----------------------------------------------------------------

DECAY_LEVELS = {
    1: ("drop_low_detail_fields", _drop_low_detail_fields),
    2: ("palette_quantize", _palette_quantize),
    3: ("coarsen_periodic", _coarsen_periodic),
    4: ("collapse_uniform_thresholds", _collapse_uniform_thresholds),
    5: ("drop_low_contribution_children", _drop_low_contribution_children),
    6: ("collapse_to_constant", _collapse_to_constant),
}


def apply_decay(memory: Memory, level: int = 1) -> Memory:
    if level < 1:
        raise ValueError("decay level must be >= 1")
    out = _clone(memory)
    # Phase 3: expand shared sub-DAGs into per-parent copies so the
    # in-place mutations below behave per-occurrence.
    duplicates = _unshare(out)
    applied = []
    before = out.total_complexity()
    for lvl in range(1, level + 1):
        name, fn = DECAY_LEVELS.get(lvl, (None, None))
        if fn is None:
            continue
        changed = fn(out)
        applied.append({"level": lvl, "name": name, "changes": int(changed)})
    after = out.total_complexity()
    out.metrics["complexity_total"] = after
    out.log("decay", level=level, before=before, after=after,
            applied=applied, unshared=int(duplicates))
    return out
