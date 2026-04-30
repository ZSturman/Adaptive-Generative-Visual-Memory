"""Adaptive Generative Visual Memory.

Encode still images into a tree of generative programs expressed in a
frame-relative coordinate system, save them as inspectable JSON, render
back at any size, and support decay / concept-style updates.
"""

from .memory import Memory, Node
from .encoder import encode_image
from .render import render_memory
from .compare import compare_images
from . import io, decay, update, recall

__all__ = [
    "Memory",
    "Node",
    "encode_image",
    "render_memory",
    "compare_images",
    "io",
    "decay",
    "update",
    "recall",
]

SCHEMA_VERSION = 2
