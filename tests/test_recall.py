"""Recall: list, summarize, and validate."""

from agvm.io import save_memory
from agvm.memory import Memory
from agvm.recall import list_memories, summarize, validate as validate_memory
from agvm.update import add_interpretation


def test_summarize_returns_useful_fields(encoded):
    s = summarize(encoded["01_horizontal_split_blue_green.png"])
    assert s["schema_version"] in (1, 2)
    assert s["node_count"] >= 1
    assert "type_counts" in s
    assert "metrics" in s
    # Phase 1: concept-aware fields are always present, even with no
    # interpretations attached (in which case they are empty).
    assert s["concepts"] == []
    assert s["concepts_expanded"] == []


def test_summarize_expands_interpretations(encoded):
    mem = Memory.from_dict(encoded["07_tree_like_nested_scene.png"].to_dict())
    evidence = mem.nodes[mem.root_id].children[:1] or [mem.root_id]
    add_interpretation(mem, mem.root_id, "tree_like", evidence)

    s = summarize(mem)
    assert "tree_like" in s["concepts"]
    assert len(s["concepts_expanded"]) == 1
    expanded = s["concepts_expanded"][0]
    assert expanded["concept"] == "tree_like"
    assert expanded["evidence"]
    assert expanded["evidence"][0]["type"] in {n.type for n in mem.nodes.values()}
    assert mem.root_id in expanded["attached_to"]


def test_list_memories(tmp_path, encoded):
    for name in ("01_horizontal_split_blue_green.png", "03_checkerboard_8x8.png"):
        save_memory(encoded[name], tmp_path / (name.replace(".png", ".json")))
    listing = list_memories(str(tmp_path))
    assert len(listing) == 2
    for entry in listing:
        assert "path" in entry and "complexity" in entry


def test_list_memories_with_concepts(tmp_path, encoded):
    name = "07_tree_like_nested_scene.png"
    mem = Memory.from_dict(encoded[name].to_dict())
    evidence = mem.nodes[mem.root_id].children[:1] or [mem.root_id]
    add_interpretation(mem, mem.root_id, "tree_like", evidence)
    save_memory(mem, tmp_path / "tagged.json")
    save_memory(encoded["01_horizontal_split_blue_green.png"], tmp_path / "plain.json")

    listing = list_memories(str(tmp_path), with_concepts=True)
    assert len(listing) == 2
    by_path = {e["path"]: e for e in listing}
    tagged = next(e for p, e in by_path.items() if p.endswith("tagged.json"))
    plain = next(e for p, e in by_path.items() if p.endswith("plain.json"))
    assert tagged["concepts"] == ["tree_like"]
    assert plain["concepts"] == []


def test_validate_clean_memories(encoded):
    for name, mem in encoded.items():
        assert validate_memory(mem) == [], f"{name} failed validation"
