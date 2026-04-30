"""Concept-style updates that preserve the original perceptual evidence.

The encoder never emits semantic labels. After encoding, callers may
attach an ``interpretation`` node that POINTS AT existing evidence
nodes by id without modifying them. This keeps the original generative
explanation intact while a higher-level reusable concept can be queried
or rendered alongside it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .memory import Memory, Node


def add_interpretation(
    memory: Memory,
    parent_id: str,
    concept: str,
    evidence_ids: List[str],
    params: Optional[Dict[str, Any]] = None,
) -> str:
    """Attach an ``interpretation`` node to ``parent_id``.

    * The interpretation has type ``"interpretation"`` so it never
      participates in rendering.
    * It records the ``concept`` name and an ``evidence`` list of the
      ids of the perceptual nodes it summarizes.
    * The parent node's ``interpretations`` list is updated; its
      ``params``, ``children``, and ``fit`` are NOT modified.
    * Each referenced evidence node has the new interpretation appended
      to its own ``interpretations`` list for back-references.

    Returns the id of the new interpretation node.
    """
    if parent_id not in memory.nodes:
        raise KeyError(f"unknown parent node: {parent_id}")
    for eid in evidence_ids:
        if eid not in memory.nodes:
            raise KeyError(f"unknown evidence node: {eid}")

    node = memory.new_node(
        "interpretation",
        params={"concept": concept, **(params or {})},
        evidence=list(evidence_ids),
        complexity=1,
    )
    memory.nodes[parent_id].interpretations.append(node.id)
    for eid in evidence_ids:
        memory.nodes[eid].interpretations.append(node.id)
    memory.log(
        "update_add_interpretation",
        parent=parent_id, concept=concept, evidence=list(evidence_ids), id=node.id,
    )
    return node.id


def remove_interpretation(memory: Memory, interpretation_id: str) -> None:
    node = memory.nodes.get(interpretation_id)
    if node is None or node.type != "interpretation":
        raise KeyError(f"not an interpretation node: {interpretation_id}")
    for other in memory.nodes.values():
        if interpretation_id in other.interpretations:
            other.interpretations = [i for i in other.interpretations if i != interpretation_id]
    del memory.nodes[interpretation_id]
    memory.log("update_remove_interpretation", id=interpretation_id)
