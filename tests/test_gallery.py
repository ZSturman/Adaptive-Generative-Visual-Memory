"""Phase 1: gallery contact-sheet rendering."""

from __future__ import annotations

import os

import numpy as np
import pytest

from agvm.gallery import GalleryRow, build_contact_sheet, build_gallery_from_dirs
from agvm.io import save_memory


def test_contact_sheet_shape(encoded, sample_targets):
    names = ("01_horizontal_split_blue_green.png", "03_checkerboard_8x8.png")
    rows = [
        GalleryRow(label=n, target=sample_targets[n], memory=encoded[n])
        for n in names
    ]
    sheet = build_contact_sheet(rows, cell_size=64)
    assert sheet.dtype == np.uint8
    assert sheet.ndim == 3 and sheet.shape[2] == 3
    # Three columns wide.
    assert sheet.shape[1] >= 3 * 64
    # At least two rows worth of vertical space.
    assert sheet.shape[0] >= 2 * (64 + 32)


def test_contact_sheet_requires_rows():
    with pytest.raises(ValueError):
        build_contact_sheet([])


def test_build_gallery_from_dirs(tmp_path, encoded, samples_dir):
    mem_dir = tmp_path / "mems"
    mem_dir.mkdir()
    chosen = ("01_horizontal_split_blue_green.png", "05_linear_gradient_left_right.png")
    for name in chosen:
        save_memory(encoded[name], str(mem_dir / (os.path.splitext(name)[0] + ".json")))

    sheet = build_gallery_from_dirs(str(samples_dir), str(mem_dir), cell_size=48)
    assert sheet.shape[2] == 3
    # Two rows -> caption strip + cell per row.
    assert sheet.shape[0] >= 2 * 48
