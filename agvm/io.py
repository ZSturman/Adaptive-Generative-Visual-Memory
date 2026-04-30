"""JSON save/load for ``Memory`` objects."""

from __future__ import annotations

import json
import os
from typing import Union

from .memory import Memory


PathLike = Union[str, os.PathLike]


def save_memory(memory: Memory, path: PathLike) -> str:
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(memory.to_dict(), fh, indent=2, sort_keys=False)
    return path


def load_memory(path: PathLike) -> Memory:
    with open(str(path), "r", encoding="utf-8") as fh:
        return Memory.from_dict(json.load(fh))
