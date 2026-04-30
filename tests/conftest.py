"""Shared pytest fixtures: cache the encoded sample memories once.

Encoding is the dominant test cost (~70s for all 12 samples). We encode
each sample once per test session and reuse the resulting Memory across
tests via session-scoped fixtures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import pytest

from agvm.encoder import encode_image, load_image_rgb
from agvm.memory import Memory


REPO = Path(__file__).resolve().parent.parent
SAMPLES = REPO / "sample_images"


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    return SAMPLES


@pytest.fixture(scope="session")
def manifest() -> list:
    with open(SAMPLES / "manifest.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def encoded() -> Dict[str, Memory]:
    out: Dict[str, Memory] = {}
    for name in sorted(os.listdir(SAMPLES)):
        if not name.lower().endswith(".png"):
            continue
        out[name] = encode_image(str(SAMPLES / name))
    return out


@pytest.fixture(scope="session")
def sample_targets() -> Dict[str, "object"]:
    out = {}
    for name in sorted(os.listdir(SAMPLES)):
        if not name.lower().endswith(".png"):
            continue
        out[name] = load_image_rgb(str(SAMPLES / name))
    return out
