"""Build a contact-sheet PNG showing target / reconstruction / diff per memory.

One image, one row per sample, three
columns ``[target | reconstruction | 4× clipped diff]`` plus a caption strip
with filename and metrics.

The gallery has no ordering opinions of its own — pass ``items`` already
sorted in the desired order. ``build_contact_sheet`` operates entirely on
in-memory arrays and a list of ``Memory`` objects so it is trivially testable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import compare as cmp_mod
from .images import load_image_rgb
from .fonts import drawable, load_font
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


def _fit_cell(arr: np.ndarray, side: int) -> np.ndarray:
    """Scale into a ``side`` x ``side`` cell, keeping proportions."""
    pil = Image.fromarray(arr)
    s = side / max(pil.size)
    pil = pil.resize((max(1, round(pil.width * s)), max(1, round(pil.height * s))), Image.BILINEAR)
    cell = Image.new("RGB", (side, side), BG_COLOR)
    cell.paste(pil, ((side - pil.width) // 2, (side - pil.height) // 2))
    return np.asarray(cell, dtype=np.uint8)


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
    font = load_font(font_size)
    title_font = load_font(font_size + 2)

    # Title row
    titles = ["target", "reconstruction", "diff (x4)"]
    y = PADDING
    for i, t in enumerate(titles):
        x = PADDING + i * (cell_w + PADDING)
        draw.text((x + 4, y + 6), t, fill=TEXT_COLOR, font=title_font)

    y_cursor = PADDING + title_h + PADDING
    for row in rows:
        info = _row_metrics(row)
        target_panel = _fit_cell(row.target, cell_size)
        recon_panel = _fit_cell(info["recon"], cell_size)
        diff_panel = _fit_cell(_diff_panel(row.target, info["recon"]), cell_size)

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
                  drawable(caption, font), fill=TEXT_COLOR, font=font)
        y_cursor += row_h

    return np.asarray(sheet, dtype=np.uint8)


def build_gallery_from_dirs(
    samples_dir: str,
    memories_dir: Optional[str] = None,
    *,
    cell_size: int = 256,
    concept_filter: Optional[str] = None,
) -> np.ndarray:
    """Convenience: pair every PNG in ``samples_dir`` with its sibling JSON
    memory in ``memories_dir`` (matched by filename stem) and render a sheet.
    Without ``memories_dir`` every sample is encoded on the spot.

    When ``concept_filter`` is given, only rows whose memory carries an
    interpretation with that concept name are included.
    """
    from .encoder import encode_image
    from .io import SUFFIXES, load_memory
    from .recall import _collect_concepts

    rows: List[GalleryRow] = []
    if not os.path.isdir(samples_dir):
        raise FileNotFoundError(f"no such directory: {samples_dir}")
    if memories_dir is not None and not os.path.isdir(memories_dir):
        raise FileNotFoundError(f"no such directory: {memories_dir}")

    for name in sorted(os.listdir(samples_dir)):
        if not name.lower().endswith(".png"):
            continue
        stem = os.path.splitext(name)[0]
        if memories_dir is None:
            memory = encode_image(os.path.join(samples_dir, name))
        else:
            mem_path = next((p for p in (os.path.join(memories_dir, stem + x) for x in SUFFIXES)
                             if os.path.exists(p)), None)
            if mem_path is None:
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
        raise ValueError(
            "no sample image has a matching memory"
            + (f" (concept filter: {concept_filter!r})" if concept_filter else "")
        )
    return build_contact_sheet(rows, cell_size=cell_size)
