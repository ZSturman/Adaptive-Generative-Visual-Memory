"""Default forgetting still does what 0.2.0a1 did (see scripts/make_baseline.py)."""

from pathlib import Path

import numpy as np
import pytest

from agvm import decay_series, load_memory, render_memory
from agvm.shapes import SHAPE_KINDS

HERE = Path(__file__).parent / "baseline"


@pytest.mark.parametrize("importance", ["error", "structure"])
def test_default_forgetting_matches_the_release(importance):
    memory, strengths = load_memory(HERE / "coffee.json.gz"), [0.2, 0.5, 0.8]
    for s, new in zip(strengths, decay_series(memory, strengths, importance=importance)):
        old = load_memory(HERE / f"coffee.{importance}.{s:g}.json.gz")

        def shapes(m):
            return {i: (n.type, {k: v for k, v in n.params.items() if k != "color"})
                    for i, n in m.nodes.items() if n.type in SHAPE_KINDS}
        assert shapes(new) == shapes(old)
        a, b = (render_memory(m, (120, 80)).astype(int) for m in (new, old))
        assert np.abs(a - b).max() <= 1
