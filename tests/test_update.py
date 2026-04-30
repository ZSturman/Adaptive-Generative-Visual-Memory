"""Concept-style updates preserve the underlying perceptual evidence."""

import copy

from agvm.update import add_interpretation, remove_interpretation


def test_add_interpretation_does_not_modify_evidence(encoded):
    name = "07_tree_like_nested_scene.png"
    mem = copy.deepcopy(encoded[name])
    # find the root node's children as evidence
    root = mem.nodes[mem.root_id]
    evidence_ids = list(root.children) or [mem.root_id]
    snapshot = {
        nid: copy.deepcopy(mem.nodes[nid].to_dict()) for nid in evidence_ids
    }
    new_id = add_interpretation(mem, mem.root_id, "concept_tree", evidence_ids)

    # interpretation node exists and is non-rendering
    inode = mem.nodes[new_id]
    assert inode.type == "interpretation"
    assert inode.params["concept"] == "concept_tree"
    assert inode.evidence == evidence_ids

    # evidence nodes have the new interpretation referenced from them but
    # their own type/params/children are untouched.
    for eid in evidence_ids:
        before = snapshot[eid]
        after = mem.nodes[eid].to_dict()
        # only the `interpretations` list is allowed to change
        for k in ("type", "params", "children", "evidence", "complexity", "fit"):
            assert before[k] == after[k], f"evidence {eid} key {k} changed"
        assert new_id in after["interpretations"]


def test_initial_encoding_emits_no_interpretation_nodes(encoded):
    for name, mem in encoded.items():
        for node in mem.nodes.values():
            assert node.type != "interpretation", (
                f"{name}: encoder emitted interpretation node {node.id}"
            )


def test_remove_interpretation(encoded):
    name = "01_horizontal_split_blue_green.png"
    mem = copy.deepcopy(encoded[name])
    root = mem.nodes[mem.root_id]
    nid = add_interpretation(mem, mem.root_id, "split", root.children)
    assert nid in mem.nodes
    remove_interpretation(mem, nid)
    assert nid not in mem.nodes
    for node in mem.nodes.values():
        assert nid not in node.interpretations
