"""Forgetting as a picture sequence: animated GIF/WebP or a still strip."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .decay import DEFAULT_IMPORTANCE, decay_series
from .memory import Memory
from .render import render_memory
from .styles import DEFAULT_SPREAD, DEFAULT_STYLE, STYLES


def forgetting_frames(memory: Memory, frames: int = 24, size: Optional[Tuple[int, int]] = None,
                      importance: str = DEFAULT_IMPORTANCE, style: str = DEFAULT_STYLE,
                      spread: float = DEFAULT_SPREAD) -> List[np.ndarray]:
    """Render ``frames`` pictures from strength 0 to 1 (inclusive)."""
    if frames < 2:
        raise ValueError("frames must be >= 2")
    size = size or fitted_size(memory, 480)
    series = decay_series(memory, np.linspace(0, 1, frames).tolist(), importance=importance,
                          style=style, spread=spread)
    out: List[np.ndarray] = []
    last = None
    for m in series:
        # Consecutive strengths often share a state; do not re-render it.
        key = (m.metrics["decay_mse"], m.metrics["complexity_total"])
        out.append(out[-1] if key == last else render_memory(m, size))
        last = key
    return out


def style_sheet(memory: Memory, strengths: Sequence[float] = (0, 0.2, 0.35, 0.5, 0.65, 0.8),
                styles: Sequence[str] = STYLES, size: Optional[Tuple[int, int]] = None,
                importance: str = DEFAULT_IMPORTANCE, spread: float = DEFAULT_SPREAD) -> np.ndarray:
    """One row per style, one column per strength, with headings."""
    from PIL import ImageDraw

    from .fonts import load_font
    w, h = size or fitted_size(memory, 220)
    left, top, gap = 104, 24, 4
    sheet = Image.new("RGB", (left + len(strengths) * (w + gap), top + len(styles) * (h + gap)), "white")
    draw, font = ImageDraw.Draw(sheet), load_font(14)
    for i, s in enumerate(strengths):
        draw.text((left + i * (w + gap), 3), f"{s:.0%} forgotten" if w >= 90 else f"{s:.0%}",
                  fill=(30, 30, 30), font=font)
    for j, style in enumerate(styles):
        y = top + j * (h + gap)
        draw.text((4, y + h // 2 - 8), style.replace("+", "+\n"), fill=(30, 30, 30), font=font)
        series = decay_series(memory, strengths, importance=importance, style=style, spread=spread)
        for i, m in enumerate(series):
            sheet.paste(Image.fromarray(render_memory(m, (w, h))), (left + i * (w + gap), y))
    return np.asarray(sheet)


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
