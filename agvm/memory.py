"""Memory data model.

A ``Memory`` is a versioned, JSON-serializable graph of generative-program
nodes addressed by string id. Using a graph (not a strict tree) lets a
later ``interpretation`` node reference existing perceptual evidence
nodes without duplicating them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = 3
SOFT_SCHEMA_VERSION = 4     # written only when a shape uses ``soft``, which v3 readers would ignore
SUPPORTED_VERSIONS = (1, 2, 3, 4)
# v1: 2D only. v2: optional ``dims`` (2 or 3) with a unit-cube frame for 3D.
# v3: ellipse / triangle / rectangle nodes, optional ``rotate`` and ``alpha``
# on shapes, and default-valued node fields may be omitted. Older files load
# unchanged and are written back as v3.


# A tiny file can describe endless work, because parts may be shared and nested.
# No real memory comes near these limits.
MAX_DRAWS, MAX_DEPTH = 100_000, 100


class MemoryFormatError(ValueError):
    """The data is not a usable memory."""


def _number(node_id: str) -> int:
    """The k of an id ``n<k>``, or -1."""
    digits = node_id[1:19]              # nothing longer is ours, and Python refuses to read huge numbers
    return int(digits) if node_id == f"n{digits}" and digits.isascii() and digits.isdigit() else -1


@dataclass
class Node:
    """A single generative program node.

    ``type`` selects a primitive registered in :mod:`agvm.primitives`.
    ``params`` are primitive-specific (always relative-frame quantities).
    ``children`` references other node ids in the same Memory; meaning
    is primitive-specific (e.g. composition layers, threshold above/below).
    ``frame_transform`` (optional dict) places this node's local frame
    inside its parent frame.
    ``interpretations`` are higher-level concept nodes added by
    :func:`agvm.update.add_interpretation` after initial encoding.
    ``evidence`` is the inverse: ids of perceptual nodes that an
    interpretation node was built from.
    ``complexity`` and ``fit`` are populated during encoding/decay.
    """

    id: str
    type: str
    params: Dict[str, Any] = field(default_factory=dict)
    children: List[str] = field(default_factory=list)
    frame_transform: Optional[Dict[str, Any]] = None
    interpretations: List[str] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)
    complexity: int = 0
    fit: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "params": self.params,
            "children": list(self.children),
            "frame_transform": self.frame_transform,
            "interpretations": list(self.interpretations),
            "evidence": list(self.evidence),
            "complexity": int(self.complexity),
            "fit": dict(self.fit),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Node":
        return cls(
            id=d["id"],
            type=d["type"],
            params=dict(d.get("params", {})),
            children=list(d.get("children", [])),
            frame_transform=d.get("frame_transform"),
            interpretations=list(d.get("interpretations", [])),
            evidence=list(d.get("evidence", [])),
            complexity=int(d.get("complexity", 0)),
            fit=dict(d.get("fit", {})),
        )


@dataclass
class Memory:
    root_id: str
    nodes: Dict[str, Node] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    # Phase 4: 2 (centered unit square, y-down) or 3 (centered unit
    # cube, z forward / toward viewer). Defaults to 2 for back-compat.
    dims: int = 2
    _next: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._next = 1 + max(map(_number, self.nodes), default=-1)

    # ---- node operations -------------------------------------------------
    def new_id(self) -> str:
        """An id that this memory has never used. Counting, not random, so results repeat exactly."""
        self._next += 1
        return f"n{self._next - 1}"

    def add(self, node: Node) -> str:
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self.nodes[node.id] = node
        self._next = max(self._next, 1 + _number(node.id))
        return node.id

    def new_node(self, type_: str, **kwargs: Any) -> Node:
        node = Node(id=self.new_id(), type=type_, **kwargs)
        self.add(node)
        return node

    def get(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def total_complexity(self) -> int:
        return sum(n.complexity for n in self.nodes.values())

    # ---- DAG queries -----------------------------------------------------
    def parent_index(self) -> Dict[str, List[str]]:
        """Return a mapping ``child_id -> [parent_id, ...]`` over rendering
        edges (``Node.children`` only, not interpretation/evidence links).

        A child id may appear under multiple parents — that is exactly
        what makes the memory a shared-node DAG. Entries are unique per
        ``(parent, child)`` edge (a node listing the same child twice in
        ``children`` will produce two entries).
        """
        parents: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for pid, node in self.nodes.items():
            for c in node.children:
                if c in parents:
                    parents[c].append(pid)
        return parents

    def ref_count(self, node_id: str) -> int:
        """Number of incoming rendering edges (parents) for ``node_id``.

        The root has ref-count 0. A node is "shared" when this returns
        ``>= 2``.
        """
        return sum(
            1
            for node in self.nodes.values()
            for c in node.children
            if c == node_id
        )

    def log(self, op: str, **info: Any) -> None:
        entry: Dict[str, Any] = {"op": op, "ts": time.time()}
        entry.update(info)
        self.history.append(entry)

    # ---- serialization ---------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        if self.dims == 3:
            frame = {
                "convention": "centered_unit_cube_z_forward",
                "extent": [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
            }
        else:
            frame = {
                "convention": "centered_unit_y_down",
                "extent": [[-1.0, 1.0], [-1.0, 1.0]],
            }
        return {
            "schema_version": SOFT_SCHEMA_VERSION if any(
                "soft" in n.params for n in self.nodes.values()) else self.schema_version,
            "dims": self.dims,
            "frame": frame,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "metrics": dict(self.metrics),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Memory":
        """Build a memory, raising :class:`MemoryFormatError` if unusable."""
        if not isinstance(d, dict) or "nodes" not in d or "root_id" not in d:
            raise MemoryFormatError("not an AGVM memory (missing 'nodes' or 'root_id')")
        try:
            ver = int(d.get("schema_version", 1))
            dims = int(d.get("dims", 2))
            nodes = {nid: Node.from_dict({"id": nid, **nd}) for nid, nd in d["nodes"].items()}
        except (TypeError, KeyError, AttributeError, ValueError) as exc:
            raise MemoryFormatError(f"malformed memory: {exc!r}") from exc
        if ver not in SUPPORTED_VERSIONS:
            raise MemoryFormatError(
                f"unsupported memory schema version {ver} (this version reads "
                f"{', '.join(map(str, SUPPORTED_VERSIONS))})")
        if dims not in (2, 3):
            raise MemoryFormatError(f"unsupported dims: {dims} (expected 2 or 3)")
        m = cls(root_id=d["root_id"], nodes=nodes, metrics=dict(d.get("metrics", {})),
                history=list(d.get("history", [])), schema_version=SCHEMA_VERSION, dims=dims)
        m.check_graph()
        return m

    def check_graph(self) -> None:
        """Raise if the render graph is dangling, cyclic, or far too much to draw."""
        if self.root_id not in self.nodes:
            raise MemoryFormatError(f"root node {self.root_id!r} does not exist")
        done: Dict[str, tuple] = {}         # id -> (parts drawn, levels), shared parts counted each time
        stack = [(self.root_id, iter(self.nodes[self.root_id].children))]
        path = {self.root_id}
        while stack:
            nid, kids = stack[-1]
            for c in kids:
                if c not in self.nodes:
                    raise MemoryFormatError(f"node {nid!r} refers to missing child {c!r}")
                if c in path:
                    raise MemoryFormatError(f"cycle in memory graph at node {c!r}")
                if c not in done:
                    stack.append((c, iter(self.nodes[c].children)))
                    path.add(c)
                    break
            else:
                stack.pop()
                path.discard(nid)
                kids_done = [done[c] for c in self.nodes[nid].children]
                draws = 1 + sum(n for n, _ in kids_done)
                depth = 1 + max((d for _, d in kids_done), default=0)
                done[nid] = (draws, depth)
                if draws > MAX_DRAWS or depth > MAX_DEPTH:
                    raise MemoryFormatError(
                        f"too much to draw (limits: {MAX_DRAWS} parts, {MAX_DEPTH} levels)")
