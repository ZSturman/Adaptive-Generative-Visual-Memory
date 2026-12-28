"""Render a labeled DAG diagram of a Memory.

Draws each node as a colored, captioned box and connects them with arrows:

* solid grey arrow      — parent → child (rendering edge)
* dashed orange arrow   — interpretation node → evidence node (semantic edge)

The output is a single PNG. We deliberately avoid Graphviz so the only
runtime dependency stays Pillow.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .fonts import drawable, load_font
from .memory import Memory


# Stable per-primitive colors. Anything not listed falls back to grey.
TYPE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "constant_color":  (180, 200, 220),
    "linear_gradient": (190, 220, 195),
    "radial_gradient": (210, 225, 195),
    "axis_threshold":  (235, 220, 180),
    "line_threshold":  (240, 210, 180),
    "checkerboard":    (215, 200, 230),
    "square_wave":     (220, 210, 235),
    "dot_grid":        (200, 220, 235),
    "gaussian_blob":   (235, 200, 215),
    "ellipse":         (200, 225, 235),
    "triangle":        (205, 235, 210),
    "rectangle":       (235, 215, 195),
    "gaussian_blob_3d": (210, 180, 240),
    "low_freq_field":  (210, 210, 210),
    "residual_field":  (225, 195, 195),
    "composition":     (245, 230, 200),
    "interpretation":  (255, 235, 170),
}
DEFAULT_COLOR = (220, 220, 220)
BG_COLOR = (250, 250, 250)
TEXT_COLOR = (20, 20, 20)
EDGE_COLOR = (120, 120, 120)
EVIDENCE_EDGE_COLOR = (215, 130, 50)


def _layer_assign(memory: Memory) -> Dict[str, int]:
    """BFS from root over child edges; nodes unreachable that way (e.g.
    floating interpretation nodes that only point at evidence) get an extra
    layer past the deepest reachable node."""
    depth: Dict[str, int] = {memory.root_id: 0}
    q = deque([memory.root_id])
    while q:
        nid = q.popleft()
        for c in memory.nodes[nid].children:
            if c in memory.nodes and c not in depth:
                depth[c] = depth[nid] + 1
                q.append(c)
    if depth:
        max_d = max(depth.values())
    else:
        max_d = 0
    for nid in memory.nodes:
        if nid not in depth:
            depth[nid] = max_d + 1
    return depth


def _box_caption(memory: Memory, node_id: str) -> List[str]:
    node = memory.nodes[node_id]
    lines = [node.type, node_id[:8]]
    if node.type == "interpretation":
        concept = node.params.get("concept", "?")
        lines = ["interpretation", str(concept), node_id[:8]]
    elif node.type == "axis_threshold":
        axis = node.params.get("axis", "?")
        t = node.params.get("t", 0.0)
        try:
            lines.insert(1, f"{axis} >= {float(t):.2f}")
        except (TypeError, ValueError):
            pass
    return lines


def render_dag_diagram(
    memory: Memory,
    *,
    box_w: int = 150,
    box_h: int = 56,
    col_gap: int = 70,
    row_gap: int = 24,
    margin: int = 24,
    font_size: int = 12,
    max_nodes: Optional[int] = None,
) -> np.ndarray:
    """Render a labeled DAG diagram as an RGB ``H x W x 3`` uint8 array.

    With ``max_nodes`` only the nodes closest to the root are drawn (concept
    labels always are) and a note says how many were left out.
    """
    depth = _layer_assign(memory)
    total = len(depth)
    if max_nodes is not None and total > max_nodes:
        labels = [n for n in depth if memory.nodes[n].type == "interpretation"]
        near = sorted((n for n in depth if n not in labels), key=lambda n: depth[n])
        shown = set(near[:max(1, max_nodes - len(labels))]) | set(labels)
        depth = {n: d for n, d in depth.items() if n in shown}
    # group nodes per layer; preserve insertion order from memory.nodes for
    # determinism across runs.
    layers: Dict[int, List[str]] = defaultdict(list)
    for nid in memory.nodes:
        if nid in depth:
            layers[depth[nid]].append(nid)

    n_layers = max(layers) + 1
    max_in_layer = max(len(layers[i]) for i in range(n_layers))

    width = margin * 2 + n_layers * box_w + (n_layers - 1) * col_gap
    height = margin * 2 + max_in_layer * box_h + max(0, max_in_layer - 1) * row_gap
    height = max(height, margin * 2 + box_h)

    img = Image.new("RGB", (width, height), BG_COLOR)
    draw = ImageDraw.Draw(img)
    font = load_font(font_size)

    # Compute box positions.
    pos: Dict[str, Tuple[int, int]] = {}
    for layer_idx in range(n_layers):
        ids = layers.get(layer_idx, [])
        layer_h = len(ids) * box_h + max(0, len(ids) - 1) * row_gap
        y0 = (height - layer_h) // 2
        x0 = margin + layer_idx * (box_w + col_gap)
        for i, nid in enumerate(ids):
            y = y0 + i * (box_h + row_gap)
            pos[nid] = (x0, y)

    # Draw rendering edges first so boxes paint over arrowheads.
    for nid, node in memory.nodes.items():
        for c in node.children:
            if nid not in pos or c not in pos:
                continue
            _arrow(draw, pos[nid], pos[c], box_w, box_h,
                   color=EDGE_COLOR, dashed=False)

    # Interpretation -> evidence dashed edges.
    for nid, node in memory.nodes.items():
        if node.type != "interpretation" or nid not in pos:
            continue
        for eid in node.evidence:
            if eid not in pos:
                continue
            _arrow(draw, pos[nid], pos[eid], box_w, box_h,
                   color=EVIDENCE_EDGE_COLOR, dashed=True)

    # Boxes.
    for nid, (x, y) in pos.items():
        node = memory.nodes[nid]
        color = TYPE_COLORS.get(node.type, DEFAULT_COLOR)
        draw.rectangle([x, y, x + box_w, y + box_h], fill=color,
                       outline=(80, 80, 80), width=1)
        lines = _box_caption(memory, nid)
        for li, line in enumerate(lines):
            draw.text((x + 8, y + 6 + li * (font_size + 2)),
                      drawable(line, font), fill=TEXT_COLOR, font=font)
        # Mark root.
        if nid == memory.root_id:
            draw.rectangle([x, y, x + box_w, y + box_h],
                           outline=(20, 80, 160), width=2)
        # Shared-node badge: top-right "xN" when ref_count >= 2.
        rc = sum(1 for other in memory.nodes.values() for c in other.children if c == nid)
        if rc >= 2:
            badge = f"x{rc}"
            bx0 = x + box_w - 26
            by0 = y - 2
            draw.rectangle([bx0, by0, bx0 + 24, by0 + 14],
                           fill=(20, 80, 160), outline=(20, 80, 160))
            draw.text((bx0 + 3, by0 + 1), badge, fill=(255, 255, 255), font=font)

    if len(pos) < total:
        draw.text((margin, 6), f"{len(pos)} of {total} nodes shown", fill=TEXT_COLOR, font=font)
    return np.asarray(img, dtype=np.uint8)


def _arrow(draw: ImageDraw.ImageDraw,
           src_xy: Tuple[int, int], dst_xy: Tuple[int, int],
           box_w: int, box_h: int,
           *, color: Tuple[int, int, int], dashed: bool) -> None:
    """Draw an arrow from the right-mid of src box to the left-mid of dst."""
    sx = src_xy[0] + box_w
    sy = src_xy[1] + box_h // 2
    dx = dst_xy[0]
    dy = dst_xy[1] + box_h // 2

    # If destination is to the left of source (back-edge), route from src
    # bottom to dst top with a vertical detour for visual clarity.
    if dx < sx:
        sy = src_xy[1] + box_h
        sx = src_xy[0] + box_w // 2
        dy = dst_xy[1]
        dx = dst_xy[0] + box_w // 2

    if dashed:
        _dashed_line(draw, (sx, sy), (dx, dy), color=color, dash=6, gap=4)
    else:
        draw.line([(sx, sy), (dx, dy)], fill=color, width=2)

    # Arrowhead.
    import math
    angle = math.atan2(dy - sy, dx - sx)
    head_len = 8
    head_w = 5
    hx = dx - head_len * math.cos(angle)
    hy = dy - head_len * math.sin(angle)
    left = (hx + head_w * math.sin(angle), hy - head_w * math.cos(angle))
    right = (hx - head_w * math.sin(angle), hy + head_w * math.cos(angle))
    draw.polygon([(dx, dy), left, right], fill=color)


def _dashed_line(draw: ImageDraw.ImageDraw,
                 a: Tuple[int, int], b: Tuple[int, int],
                 *, color: Tuple[int, int, int],
                 dash: int, gap: int) -> None:
    import math
    x0, y0 = a
    x1, y1 = b
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist == 0:
        return
    step = dash + gap
    n = int(dist // step) + 1
    for i in range(n):
        t0 = (i * step) / dist
        t1 = min(((i * step) + dash) / dist, 1.0)
        if t0 >= 1.0:
            break
        sx = x0 + (x1 - x0) * t0
        sy = y0 + (y1 - y0) * t0
        ex = x0 + (x1 - x0) * t1
        ey = y0 + (y1 - y0) * t1
        draw.line([(sx, sy), (ex, ey)], fill=color, width=2)
