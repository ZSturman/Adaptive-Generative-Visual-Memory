"""Adaptive Generative Visual Memory.

Store pictures as small, readable programs of parametric shapes; render
them at any size; and let them forget detail in order of importance.
"""

__version__ = "0.3.0.dev0"

from .compare import compare_images
from .decay import apply_decay, decay_series
from .encoder import encode_image, encode_rgbd
from .io import load_memory, save_memory
from .memory import SCHEMA_VERSION, Memory, MemoryFormatError, Node
from .render import render_memory, render_rgbd
from .update import add_interpretation
from . import decay, io, recall, update

__all__ = [
    "Memory", "MemoryFormatError", "Node", "SCHEMA_VERSION", "__version__",
    "add_interpretation", "apply_decay", "compare_images", "decay", "decay_series",
    "encode_image", "encode_rgbd", "io", "load_memory", "recall", "render_memory",
    "render_rgbd", "save_memory", "update",
]
