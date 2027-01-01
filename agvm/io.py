"""Save and load ``Memory`` objects as JSON (optionally gzipped)."""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import zlib
from typing import Any, Dict, Union

from .memory import Memory, MemoryFormatError


PathLike = Union[str, "os.PathLike[str]"]
SUFFIXES = (".json", ".json.gz")
MAX_BYTES = 256_000_000            # unpacked. Memories are a few megabytes at most


def json_safe(value: Any) -> Any:
    """Replace infinities and NaNs, which JSON cannot express, with ``None``."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def _slim(node: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the id (it is the key) and fields that hold their default."""
    return {k: v for k, v in node.items() if k != "id" and v not in ([], {}, None)}


def dumps(memory: Memory, *, pretty: bool = True) -> str:
    """Serialize to strict JSON; ``pretty`` puts one node on each line."""
    d = json_safe(memory.to_dict())
    d["nodes"] = {nid: _slim(n) for nid, n in d["nodes"].items()}

    def enc(v: Any) -> str:
        return json.dumps(v, allow_nan=False, separators=(", ", ": ") if pretty else (",", ":"))

    if not pretty:
        return enc(d)
    nodes = ",\n".join(f"    {enc(nid)}: {enc(n)}" for nid, n in d.pop("nodes").items())
    head = [f"  {enc(k)}: {enc(v)}" for k, v in d.items()]
    head.insert(4, '  "nodes": {\n' + nodes + "\n  }")
    return "{\n" + ",\n".join(head) + "\n}\n"


def save_memory(memory: Memory, path: PathLike, *, pretty: bool = True) -> str:
    """Write a memory; a ``.gz`` suffix compresses it. Returns the path."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = dumps(memory, pretty=pretty).encode("utf-8")
    if path.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    # Write beside the target and swap, so a crash cannot truncate a memory.
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def _check_parts(memory: Memory) -> None:
    """Raise if a part is unknown, incomplete or not a number, by drawing everything very small."""
    from .render import render_memory

    for nid, node in memory.nodes.items():
        try:
            json.dumps([node.params, node.frame_transform], allow_nan=False)
        except ValueError as exc:
            raise MemoryFormatError(f"node {nid!r} has a value that is not a finite number") from exc
    try:
        render_memory(memory, (2, 2))
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError) as exc:
        raise MemoryFormatError(f"cannot be drawn ({exc!r})") from exc


def load_memory(path: PathLike) -> Memory:
    """Read a memory, raising ``MemoryFormatError`` if it is not one or cannot be drawn."""
    path = os.fspath(path)
    with open(path, "rb") as fh:
        data = fh.read()
    try:
        if data[:2] == b"\x1f\x8b":
            data = gzip.GzipFile(fileobj=io.BytesIO(data)).read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise MemoryFormatError(f"larger than {MAX_BYTES // 1_000_000} MB unpacked")
        memory = Memory.from_dict(json.loads(data.decode("utf-8")))
        _check_parts(memory)
        return memory
    except MemoryFormatError as exc:
        raise MemoryFormatError(f"{path}: {exc}") from exc
    except (ValueError, OSError, EOFError, RecursionError, zlib.error) as exc:
        raise MemoryFormatError(f"{path}: not valid JSON ({exc})") from exc
