"""Forgetting as a picture sequence: animated GIF/WebP or a still strip."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .decay import DEFAULT_IMPORTANCE, decay_series
from .memory import Memory
from .render import render_memory


def forgetting_frames(memory: Memory, frames: int = 24, size: Optional[Tuple[int, int]] = None,
                      importance: str = DEFAULT_IMPORTANCE) -> List[np.ndarray]:
    """Render ``frames`` pictures from strength 0 to 1 (inclusive)."""
    if frames < 2:
        raise ValueError("frames must be >= 2")
    size = size or fitted_size(memory, 480)
    series = decay_series(memory, np.linspace(0, 1, frames).tolist(), importance=importance)
    out: List[np.ndarray] = []
    last = None
    for m in series:
        # Consecutive strengths often share a state; do not re-render it.
        key = (m.metrics["decay_mse"], m.metrics["complexity_total"])
        out.append(out[-1] if key == last else render_memory(m, size))
        last = key
    return out


def fitted_size(memory: Memory, long_side: int) -> Tuple[int, int]:
    """The memory's source size scaled down to at most ``long_side``."""
    w, h = memory.metrics.get("source_size") or (long_side, long_side)
    s = min(1.0, long_side / max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def save_animation(path: str, frames: Sequence[np.ndarray], *, frame_ms: int = 120,
                   hold_ms: int = 900, bounce: bool = True) -> None:
    """Write a looping ``.gif``/``.webp``, or a side-by-side ``.png``/``.jpg`` strip."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".jpg", ".jpeg"):
        gap = np.full((frames[0].shape[0], 4, 3), 255, np.uint8)
        parts = [p for f in frames for p in (gap, f)][1:]
        Image.fromarray(np.concatenate(parts, axis=1)).save(path)
        return
    if ext not in (".gif", ".webp"):
        raise ValueError("output must end in .gif, .webp, .png or .jpg")
    order = list(frames) + (list(frames[-2:0:-1]) if bounce else [])
    ms = [frame_ms] * len(order)
    ms[0] = ms[len(frames) - 1] = hold_ms
    images = [Image.fromarray(f) for f in order]
    images[0].save(path, save_all=True, append_images=images[1:], duration=ms, loop=0)
