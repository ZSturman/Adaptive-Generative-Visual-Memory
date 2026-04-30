"""Memory data model.

A ``Memory`` is a versioned, JSON-serializable graph of generative-program
nodes addressed by string id. Using a graph (not a strict tree) lets a
later ``interpretation`` node reference existing perceptual evidence
nodes without duplicating them.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = 2
# v1 was 2D-only with implicit ``frame.convention="centered_unit_y_down"``.
# v2 adds an optional ``dims`` field (2 or 3) and, when ``dims==3``,
# uses ``convention="centered_unit_cube_z_forward"`` with a unit cube
# extent. The loader accepts both v1 and v2; v1 files are silently
# upgraded to v2 with ``dims=2`` and render byte-identically.


def new_id(prefix: str = "n") -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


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

    # ---- node operations -------------------------------------------------
    def add(self, node: Node) -> str:
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self.nodes[node.id] = node
        return node.id

    def new_node(self, type_: str, **kwargs: Any) -> Node:
        node = Node(id=new_id(), type=type_, **kwargs)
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
            "schema_version": self.schema_version,
            "dims": self.dims,
            "frame": frame,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "metrics": dict(self.metrics),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Memory":
        ver = int(d.get("schema_version", 1))
        if ver not in (1, 2):
            raise ValueError(
                f"unsupported memory schema version: {ver} "
                f"(expected 1 or 2)"
            )
        # v1 files predate the ``dims`` field and are implicitly 2D.
        dims = int(d.get("dims", 2))
        if dims not in (2, 3):
            raise ValueError(f"unsupported dims: {dims} (expected 2 or 3)")
        nodes = {nid: Node.from_dict(nd) for nid, nd in d["nodes"].items()}
        m = cls(
            root_id=d["root_id"],
            nodes=nodes,
            metrics=dict(d.get("metrics", {})),
            history=list(d.get("history", [])),
            # Always upgrade to current schema on load so save round-trips
            # produce a v2 file regardless of source version.
            schema_version=SCHEMA_VERSION,
            dims=dims,
        )
        return m
