"""Build a contact-sheet PNG showing target / reconstruction / diff per memory.

This is a portfolio-quality artifact: one image, one row per sample, three
columns ``[target | reconstruction | 4× clipped diff]`` plus a caption strip
with filename and metrics.

The gallery has no ordering opinions of its own — pass ``items`` already
sorted in the desired order. ``build_contact_sheet`` operates entirely on
in-memory arrays and a list of ``Memory`` objects so it is trivially testable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import compare as cmp_mod
from .encoder import load_image_rgb
from .memory import Memory
from .render import render_memory


@dataclass
class GalleryRow:
    """A single row's worth of inputs to the gallery."""

    label: str
    target: np.ndarray  # H x W x 3, uint8
    memory: Memory
    concepts: Optional[Sequence[str]] = None


CAPTION_HEIGHT = 32
PADDING = 8
BG_COLOR = (245, 245, 245)
TEXT_COLOR = (32, 32, 32)


def _load_font(size: int = 13) -> ImageFont.ImageFont:
    """Pick a readable default font, falling back to PIL's bitmap font."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _resize_uint8(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """``size`` is ``(width, height)``."""
    pil = Image.fromarray(arr)
    if pil.size != size:
        pil = pil.resize(size, Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def _row_metrics(row: GalleryRow) -> dict:
    H, W = row.target.shape[:2]
    recon = render_memory(row.memory, size=(W, H))
    return {
        "recon": recon,
        "metrics": cmp_mod.compare_images(row.target, recon),
        "complexity": row.memory.total_complexity(),
        "nodes": len(row.memory.nodes),
    }


def _diff_panel(target: np.ndarray, recon: np.ndarray) -> np.ndarray:
    a = target.astype(np.float64) / 255.0
    b = recon.astype(np.float64) / 255.0
    diff = np.clip(np.abs(a - b) * 4.0, 0.0, 1.0)
    return (diff * 255 + 0.5).astype(np.uint8)


def build_contact_sheet(
    rows: Sequence[GalleryRow],
    cell_size: int = 256,
    *,
    font_size: int = 13,
) -> np.ndarray:
    """Compose all rows into one ``H x W x 3`` uint8 image.

    Layout (per row): ``[target | recon | diff]`` plus a caption strip below
    showing the filename and the row's metrics. A title strip at the very top
    labels the columns.
    """
    if not rows:
        raise ValueError("build_contact_sheet requires at least one row")

    cell_w = cell_h = cell_size
    cols = 3
    sheet_w = PADDING + cols * (cell_w + PADDING)
    title_h = CAPTION_HEIGHT
    row_h = cell_h + CAPTION_HEIGHT + PADDING
    sheet_h = PADDING + title_h + PADDING + len(rows) * row_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(sheet)
    font = _load_font(font_size)
    title_font = _load_font(font_size + 2)

    # Title row
    titles = ["target", "reconstruction", "diff (4×)"]
    y = PADDING
    for i, t in enumerate(titles):
        x = PADDING + i * (cell_w + PADDING)
        draw.text((x + 4, y + 6), t, fill=TEXT_COLOR, font=title_font)

    y_cursor = PADDING + title_h + PADDING
    for row in rows:
        info = _row_metrics(row)
        target_panel = _resize_uint8(row.target, (cell_w, cell_h))
        recon_panel = _resize_uint8(info["recon"], (cell_w, cell_h))
        diff_panel = _resize_uint8(_diff_panel(row.target, info["recon"]),
                                   (cell_w, cell_h))

        for i, panel in enumerate((target_panel, recon_panel, diff_panel)):
            x = PADDING + i * (cell_w + PADDING)
            sheet.paste(Image.fromarray(panel), (x, y_cursor))
            draw.rectangle([x, y_cursor, x + cell_w - 1, y_cursor + cell_h - 1],
                           outline=(200, 200, 200), width=1)

        m = info["metrics"]
        caption = (
            f"{row.label}    "
            f"mse={m['mse']:.4f}  psnr={m['psnr']:.2f} dB  "
            f"complexity={info['complexity']}  nodes={info['nodes']}"
        )
        if row.concepts:
            caption += "    concepts=" + ", ".join(row.concepts)
        draw.text((PADDING + 4, y_cursor + cell_h + 6),
                  caption, fill=TEXT_COLOR, font=font)
        y_cursor += row_h

    return np.asarray(sheet, dtype=np.uint8)


def build_gallery_from_dirs(
    samples_dir: str,
    memories_dir: str,
    *,
    cell_size: int = 256,
    concept_filter: Optional[str] = None,
) -> np.ndarray:
    """Convenience: pair every PNG in ``samples_dir`` with its sibling JSON
    memory in ``memories_dir`` (matched by filename stem) and render a sheet.

    When ``concept_filter`` is given, only rows whose memory carries an
    interpretation with that concept name are included.
    """
    from .io import load_memory  # local import to avoid cycle at module load
    from .recall import _collect_concepts

    rows: List[GalleryRow] = []
    if not os.path.isdir(samples_dir):
        raise FileNotFoundError(samples_dir)
    if not os.path.isdir(memories_dir):
        raise FileNotFoundError(memories_dir)

    for name in sorted(os.listdir(samples_dir)):
        if not name.lower().endswith(".png"):
            continue
        stem = os.path.splitext(name)[0]
        mem_path = os.path.join(memories_dir, stem + ".json")
        if not os.path.exists(mem_path):
            continue
        memory = load_memory(mem_path)
        concepts = [c["concept"] for c in _collect_concepts(memory)
                    if c.get("concept")]
        if concept_filter is not None and concept_filter not in concepts:
            continue
        target = load_image_rgb(os.path.join(samples_dir, name))
        rows.append(GalleryRow(
            label=name, target=target, memory=memory,
            concepts=list(dict.fromkeys(concepts)) or None,
        ))

    if not rows:
        raise RuntimeError(
            "no rows to render"
            + (f" (concept filter: {concept_filter!r})" if concept_filter else "")
        )
    return build_contact_sheet(rows, cell_size=cell_size)
