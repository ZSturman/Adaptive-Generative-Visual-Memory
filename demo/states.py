"""What the demo page needs to know about a memory.

Used twice: by ``build.py`` for the ready-made examples and, inside the
browser, by ``worker.js`` for uploads and edits.
"""

from __future__ import annotations

import json
import math

import numpy as np

from agvm import MemoryFormatError, add_interpretation, decay_series, render_memory
from agvm.compare import psnr
from agvm.decay import DEFAULT_IMPORTANCE
from agvm.io import dumps
from agvm.memory import Memory
from agvm.shapes import SHAPE_KINDS, geometry
from agvm.styles import DEFAULT_STYLE

STEPS = 25


def _outline(node):
    g = geometry(node.type, node.params)
    if node.type == "triangle":
        return g.reshape(3, 2)
    cx, cy, rx, ry, th = g
    if node.type == "rectangle":
        unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    else:
        t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        unit = np.stack([np.cos(t), np.sin(t)], 1) * (1.5 if node.type == "gaussian_blob" else 1)
    p = unit * [rx, ry]
    c, s = math.cos(th), math.sin(th)
    return p @ np.array([[c, s], [-s, c]]) + [cx, cy]


def parts(memory):
    """Every part in painting order, with an outline where it has one."""
    out = []

    def visit(nid, place):
        node = memory.nodes[nid]
        ft = node.frame_transform
        if ft:
            c, s = math.cos(ft.get("rotate", 0.0)), math.sin(ft.get("rotate", 0.0))
            scale, move, outer = ft.get("scale", (1, 1)), ft.get("translate", (0, 0)), place

            def place(p):
                return outer((p * scale) @ np.array([[c, s], [-s, c]]) + move)
        if node.type == "composition":
            for child in node.children:
                visit(child, place)
        elif node.type != "interpretation":
            line = place(_outline(node)).round(3).tolist() if node.type in SHAPE_KINDS else None
            out.append({"id": nid, "type": node.type, "params": node.params, "outline": line})
            for child in node.children:
                visit(child, place)

    visit(memory.root_id, lambda p: p)
    return out


def inside(memory, box):
    """Ids of the shapes centered in ``(x0, y0, x1, y1)`` and not larger than it."""
    x0, y0, x1, y1 = box
    found = []
    for part in parts(memory):
        if part["outline"]:
            p = np.array(part["outline"])
            (cx, cy), (w, h) = p.mean(0), np.ptp(p, axis=0)
            if x0 <= cx <= x1 and y0 <= cy <= y1 and w <= 1.3 * (x1 - x0) and h <= 1.3 * (y1 - y0):
                found.append(part["id"])
    return list(dict.fromkeys(found))


def edit(memory, op):
    """Apply one change from the page and return the new memory."""
    m = Memory.from_dict(json.loads(dumps(memory)))
    ids = [i for i in op.get("ids", []) if i in m.nodes]
    if op["do"] == "label":
        add_interpretation(m, m.root_id, op["name"], ids)
    elif op["do"] == "change":
        m.nodes[ids[0]].params = op["params"]
        try:
            picture = render_memory(m, (32, 32))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"That part cannot be drawn: {exc}") from None
        assert picture.shape == (32, 32, 3)
    elif op["do"] == "remove":
        gone = set(ids) - {m.root_id}
        for n in m.nodes.values():
            n.children = [c for c in n.children if c not in gone]
            n.evidence = [e for e in n.evidence if e not in gone]
            n.interpretations = [i for i in n.interpretations if i not in gone]
        for i in gone:
            del m.nodes[i]
        # Wrappers that only placed a removed shape are empty now.
        for n in [n for n in m.nodes.values() if n.type == "composition" and not n.children]:
            if n.id != m.root_id:
                return edit(m, {"do": "remove", "ids": [n.id]})
        if not m.nodes[m.root_id].children and m.nodes[m.root_id].type == "composition":
            raise ValueError("The last part cannot be removed.")
    else:
        raise ValueError(f"unknown change {op['do']!r}")
    return m


def describe(memory, rgb, progress=lambda done, total: None, style=DEFAULT_STYLE):
    """Return ``(info, frames)``: JSON-ready facts and one render per distinct state."""
    h, w = rgb.shape[:2]
    states, frames, last = [], [], None
    strengths = [i / (STEPS - 1) for i in range(STEPS)]
    for i, m in enumerate(decay_series(memory, strengths, importance=DEFAULT_IMPORTANCE, style=style)):
        key = (m.metrics["decay_mse"], m.metrics["complexity_total"])
        if key != last:
            frames.append(render_memory(m, (w, h)))
            last = key
        left = [n.id for n in m.nodes.values() if n.type != "interpretation"]
        states.append({"strength": strengths[i], "frame": len(frames) - 1, "parts": len(left),
                       "psnr": round(min(99.0, float(psnr(rgb, frames[-1]))), 1), "left": left})
        progress(i + 1, STEPS)
    labels = [{"id": n.id, "name": n.params["concept"], "evidence": n.evidence}
              for n in memory.nodes.values() if n.type == "interpretation"]
    return {"w": w, "h": h, "style": style, "frames": len(frames), "states": states,
            "parts": parts(memory), "labels": labels}, frames


__all__ = ["MemoryFormatError", "STEPS", "describe", "edit", "inside", "parts"]
