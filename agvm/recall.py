"""Recall: list, summarize, and validate saved memories."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from .io import SUFFIXES, load_memory
from .memory import SUPPORTED_VERSIONS, Memory
from .primitives import REGISTRY


def _collect_concepts(memory: Memory) -> List[Dict[str, Any]]:
    """Return one entry per ``interpretation`` node, with concept name and
    expanded evidence summaries.

    Each entry has the shape::

        {
          "id": "n…",
          "concept": "tree_like",
          "params": { ... },             # full params (minus the concept key)
          "evidence": [
              {"id": "n…", "type": "axis_threshold"},
              ...
          ],
          "attached_to": ["n…", ...],    # parent nodes that point at this
                                          # interpretation via .interpretations
        }
    """
    out: List[Dict[str, Any]] = []
    for node in memory.nodes.values():
        if node.type != "interpretation":
            continue
        params = dict(node.params)
        concept = params.pop("concept", None)
        evidence = [
            {
                "id": eid,
                "type": memory.nodes[eid].type if eid in memory.nodes else "?missing",
            }
            for eid in node.evidence
        ]
        attached_to = [
            other.id
            for other in memory.nodes.values()
            if node.id in other.interpretations and other.id != node.id
        ]
        out.append({
            "id": node.id,
            "concept": concept,
            "params": params,
            "evidence": evidence,
            "attached_to": attached_to,
        })
    return out


def list_memories(directory: str, with_concepts: bool = False) -> List[Dict[str, Any]]:
    """Return a sorted list of memory summaries in ``directory``.

    Each entry contains ``path, source, mse, psnr, complexity, node_count``.
    When ``with_concepts`` is true, each entry also includes a ``concepts``
    list of unique concept names attached anywhere in the memory.
    """
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(directory):
        return out
    for name in sorted(os.listdir(directory)):
        if not name.endswith(SUFFIXES):
            continue
        path = os.path.join(directory, name)
        try:
            mem = load_memory(path)
        except Exception as exc:
            out.append({"path": path, "error": str(exc)})
            continue
        entry: Dict[str, Any] = {
            "path": path,
            "source": mem.metrics.get("source"),
            "mse": mem.metrics.get("mse"),
            "psnr": mem.metrics.get("psnr"),
            "complexity": mem.metrics.get("complexity_total", mem.total_complexity()),
            "node_count": len(mem.nodes),
        }
        if with_concepts:
            concepts: List[str] = []
            for c in _collect_concepts(mem):
                name_ = c.get("concept")
                if name_ and name_ not in concepts:
                    concepts.append(name_)
            entry["concepts"] = concepts
        out.append(entry)
    return out


def summarize(memory: Memory) -> Dict[str, Any]:
    """Return a structured human-readable summary of a memory."""
    type_counts: Dict[str, int] = {}
    for node in memory.nodes.values():
        type_counts[node.type] = type_counts.get(node.type, 0) + 1
    concepts_expanded = _collect_concepts(memory)
    concept_names: List[str] = []
    for c in concepts_expanded:
        name = c.get("concept")
        if name and name not in concept_names:
            concept_names.append(name)
    # DAG metrics: count nodes with ref_count >= 2 over rendering edges.
    parents = memory.parent_index()
    shared_nodes = sum(1 for nid, ps in parents.items() if len(ps) >= 2)
    max_ref_count = max((len(ps) for ps in parents.values()), default=0)
    return {
        "schema_version": memory.schema_version,
        "root_id": memory.root_id,
        "root_type": memory.nodes[memory.root_id].type,
        "node_count": len(memory.nodes),
        "unique_nodes": len(memory.nodes),
        "shared_nodes": shared_nodes,
        "max_ref_count": max_ref_count,
        "complexity_total": memory.total_complexity(),
        "type_counts": type_counts,
        "metrics": dict(memory.metrics),
        "history": list(memory.history),
        # Backward-compatible: previously a flat list of interpretation node ids.
        "interpretations": [c["id"] for c in concepts_expanded],
        # New in Phase 1: concept-name aware views.
        "concepts": concept_names,
        "concepts_expanded": concepts_expanded,
    }


def validate(memory: Memory) -> List[str]:
    """Return a list of structural issues; empty list means OK."""
    issues: List[str] = []
    if memory.schema_version not in SUPPORTED_VERSIONS:
        issues.append(f"unexpected schema_version: {memory.schema_version}")
    if memory.root_id not in memory.nodes:
        issues.append(f"root_id {memory.root_id!r} not in nodes")
    for nid, node in memory.nodes.items():
        if node.id != nid:
            issues.append(f"node id mismatch: key={nid} node.id={node.id}")
        if node.type not in REGISTRY:
            issues.append(f"unknown node type: {node.type} (id {nid})")
        for c in node.children:
            if c not in memory.nodes:
                issues.append(f"dangling child {c!r} from {nid}")
        for e in node.evidence:
            if e not in memory.nodes:
                issues.append(f"dangling evidence {e!r} from {nid}")
        for i in node.interpretations:
            if i not in memory.nodes:
                issues.append(f"dangling interpretation {i!r} from {nid}")
        # geometry must NOT contain pixel-y keys
        for forbidden in ("width", "height", "px", "pixels"):
            if forbidden in node.params:
                issues.append(f"node {nid} params contain pixel key {forbidden!r}")
    # reachability: every node should be reachable from the root via
    # rendering-children edges or interpretation/evidence overlay edges.
    if memory.root_id in memory.nodes:
        reachable = {memory.root_id}
        stack = [memory.root_id]
        while stack:
            nid = stack.pop()
            node = memory.nodes[nid]
            for nxt in (*node.children, *node.interpretations, *node.evidence):
                if nxt in memory.nodes and nxt not in reachable:
                    reachable.add(nxt)
                    stack.append(nxt)
        for nid in memory.nodes:
            if nid not in reachable:
                issues.append(f"orphan node {nid!r} not reachable from root")
    return issues
