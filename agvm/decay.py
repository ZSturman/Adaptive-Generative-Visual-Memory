"""Forgetting: keep the gist, lose the detail.

For every memory there is one *forgetting order*. It is found by asking the
question backwards: starting from a single color, which piece of the memory
brings the picture closest to the full memory? Then which piece next? The
result ranks every layer (and every intermediate simplification of the
bottom structure) from essential to incidental, and decay forgets from the
incidental end. "Closest" is judged by an
:class:`agvm.importance.ImportanceModel`.

Bottom structure and layers are ranked together, in units of picture
restored per unit of complexity, so a coarse color field can outrank a pile
of shapes. ``docs/BENCHMARKS.md`` compares the importance models with
simpler orderings.

After each cut the colors of the surviving layers are re-solved so that
they stand in for what was lost. Guarantees, all tested:

* complexity never increases with strength;
* a layer forgotten at one strength is also forgotten at every higher one;
* the source image is never consulted, only the memory itself.

``strength`` runs from 0 (untouched) to 1 (one color). The complexity
budget is ``C0 * (1 - strength) ** 3``, which makes equal steps of strength
look like roughly equal steps of loss. A memory that is already tiny has
few possible states, so it changes in few steps.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .frame import build_grid
from .importance import ImportanceModel, working_grid
from .memory import Memory, Node
from .primitives import BASE_COMPLEXITY
from .render import _collect_3d_leaves, render_leaf_3d, render_node
from .shapefit import solve_colors
from .shapes import SHAPE_KINDS
from .styles import (DEFAULT_SPREAD, DEFAULT_STYLE, ages, defocused, focus_loss, gray,
                     parse_style, worn)


MAX_LEVEL = 6
DEFAULT_IMPORTANCE = "error"
# Losing evidence that a concept points at is this much more costly.
CONCEPT_PROTECTION = 4.0


def _clone(memory: Memory) -> Memory:
    return Memory.from_dict(copy.deepcopy(memory.to_dict()))


def _unshare(memory: Memory, root_id: str) -> int:
    """Give the graph under ``root_id`` private copies of any node that is
    also referenced from elsewhere, so it can be edited in place."""
    refs = Counter(c for n in memory.nodes.values() for c in n.children)
    copies = 0

    def walk(parent: Node) -> None:
        nonlocal copies
        for slot, cid in enumerate(list(parent.children)):
            node = memory.nodes[cid]
            if refs[cid] > 1:
                refs[cid] -= 1
                node = Node.from_dict(copy.deepcopy(node.to_dict()))
                node.id = memory.new_id()
                memory.add(node)
                refs.update(node.children)
                refs[node.id] = 1
                parent.children[slot] = node.id
                copies += 1
            walk(node)

    walk(memory.nodes[root_id])
    return copies


def _render_reach(memory: Memory, root_id: str) -> List[str]:
    seen, stack = [], [root_id]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.append(nid)
        stack.extend(memory.nodes[nid].children)
    return seen


def drawn_complexity(memory: Memory) -> int:
    """Complexity of nodes that draw something (concept labels excluded)."""
    return sum(memory.nodes[n].complexity for n in _render_reach(memory, memory.root_id))


def _collect_garbage(memory: Memory) -> None:
    """Delete forgotten nodes but keep every concept label.

    A concept outlives its evidence: evidence ids that no longer exist are
    dropped, and a label left without any anchor is attached to the root.
    """
    live = set(_render_reach(memory, memory.root_id))
    concepts = {n for n, node in memory.nodes.items() if node.type == "interpretation"}
    for nid in list(memory.nodes):
        if nid not in live and nid not in concepts:
            del memory.nodes[nid]
    anchored: set = set()
    for node in memory.nodes.values():
        node.interpretations = [i for i in node.interpretations if i in memory.nodes]
        node.evidence = [e for e in node.evidence if e in memory.nodes]
        anchored.update(node.interpretations)
    root = memory.nodes[memory.root_id]
    root.interpretations.extend(sorted(concepts - anchored))


@dataclass
class _Layer:
    child_id: str              # id in the root's children
    leaf_id: str               # node whose "color" paints the layer, if uniform
    uniform: bool
    reach: List[str]           # every node this layer draws with
    guard: float


@dataclass
class _Base:
    """One version of the bottom layer, from intact to a single color."""
    root_id: str
    nodes: Dict[str, dict]
    rgb: np.ndarray
    complexity: int


class _Forgetter:
    def __init__(self, memory: Memory, importance: str, seed: int):
        self.mem = memory
        self.rng = np.random.default_rng(seed)
        w, h = memory.metrics.get("source_size") or (1, 1)
        self.w, self.h = working_grid(w, h)
        self.X, self.Y = build_grid(self.w, self.h)
        self.evidence = {e for n in memory.nodes.values() for e in n.evidence}
        self._normalise_root()
        self._load_layers()
        self.ref = self._paint(self.base, self.W, self.C)
        self.model = ImportanceModel(importance, self.ref.reshape(self.h, self.w, 3))
        self.bases = self._base_versions()
        self.path = self._rank()
        self._arrival: Optional[np.ndarray] = None

    @staticmethod
    def _paint(base, W, C) -> np.ndarray:
        for a, c in zip(W, C):
            base = base * (1 - a[:, None]) + c * a[:, None]
        return base

    # -- set-up ----------------------------------------------------------
    def _normalise_root(self) -> None:
        """Make the root a plain composition whose children are the layers."""
        m = self.mem
        root = m.nodes[m.root_id]
        if m.dims == 3:
            leaves = sorted(_collect_3d_leaves(m, m.root_id), key=lambda t: t[1])
            if root.type != "composition":
                return
            kids = []
            for nid, _, chain in leaves:
                for t in reversed(chain):
                    nid = m.new_node("composition", children=[nid], complexity=0,
                                     frame_transform=t.to_dict()).id
                kids.append(nid)
            root.children, root.frame_transform = kids, None
        elif root.type == "composition" and root.frame_transform:
            top = m.new_node("composition", children=[root.id], complexity=0)
            top.interpretations, root.interpretations = root.interpretations, []
            m.root_id = top.id

    def _draw(self, nid: str) -> Tuple[np.ndarray, np.ndarray]:
        if self.mem.dims == 3:
            rgb = np.zeros((self.h, self.w, 3))
            a = np.zeros((self.h, self.w))
            for leaf in _collect_3d_leaves(self.mem, nid):    # one per layer
                rgb, a = render_leaf_3d(self.mem, leaf, self.X, self.Y)
        else:
            rgb, a = render_node(self.mem, nid, self.X, self.Y)
        return (np.clip(rgb, 0, 1).reshape(-1, 3).astype(np.float32),
                a.reshape(-1).astype(np.float32))

    def _guard(self, nid: str) -> float:
        hit = self.evidence.intersection(_render_reach(self.mem, nid))
        return CONCEPT_PROTECTION if hit else 1.0

    def _load_layers(self) -> None:
        root = self.mem.nodes[self.mem.root_id]
        layered = root.type == "composition"
        ids = root.children if layered else [root.id]
        self.root_labels = list(root.interpretations) if layered else []
        if not ids:
            raise ValueError("cannot decay a memory that draws nothing")
        self.base_id = ids[0]
        if self.mem.dims == 2:
            _unshare(self.mem, ids[0])
        rgb, a = self._draw(ids[0])
        self.base = rgb * a[:, None]
        self.layers: List[_Layer] = []
        W, C = [], []
        for cid in ids[1:]:
            rgb, a = self._draw(cid)
            leaf = self.mem.nodes[cid]
            while leaf.type == "composition" and len(leaf.children) == 1:
                leaf = self.mem.nodes[leaf.children[0]]
            uniform = leaf.type in SHAPE_KINDS + ("gaussian_blob_3d",)
            self.layers.append(_Layer(cid, leaf.id, uniform, _render_reach(self.mem, cid),
                                      self._guard(cid)))
            W.append(a)
            C.append(rgb)
        P = self.X.size
        self.W = np.stack(W) if W else np.zeros((0, P), np.float32)
        self.C = np.stack(C) if C else np.zeros((0, P, 3), np.float32)

    # -- base simplifications ---------------------------------------------
    def _propose_base_edits(self) -> list:
        """Edits inside the opaque bottom layer: ``(delta, apply, saved, guard)``."""
        m, out = self.mem, []

        def visit(nid: str) -> None:
            node = m.nodes[nid]
            if node.type == "composition":
                for cid in node.children[1:]:
                    if len(node.children) >= 2:
                        def drop(node=node, cid=cid):
                            node.children.remove(cid)
                        out.append(self._try(node, drop, cid))
                if node.children and not node.frame_transform:
                    visit(node.children[0])
                return
            if node.type == "constant_color":
                return
            if node.type == "low_freq_field" and node.params.get("grid", 0) >= 4:
                def halve(node=node):
                    v = np.asarray(node.params["values"], dtype=np.float64)
                    g = v.shape[0] // 2
                    v = v[: 2 * g, : 2 * g].reshape(g, 2, g, 2, 3).mean(axis=(1, 3))
                    node.params = {"values": np.round(v, 4).tolist(), "grid": g}
                    node.complexity = g * g
                out.append(self._try(node, halve, nid))
            else:
                def flatten(node=node):
                    color = self._best_constant(node)
                    node.type, node.children = "constant_color", []
                    node.params = {"rgb": color}
                    node.complexity = BASE_COMPLEXITY["constant_color"]
                    node.frame_transform = None
                out.append(self._try(node, flatten, nid))
            for cid in node.children:
                visit(cid)

        visit(self.base_id)
        return [e for e in out if e is not None]

    def _best_constant(self, node: Node) -> List[float]:
        """Mean color a node currently contributes where it is visible."""
        backup = (node.type, node.params, node.children, node.frame_transform)
        node.type, node.children, node.frame_transform = "constant_color", [], None
        renders = []
        for v in (0.0, 1.0):
            node.params = {"rgb": [v] * 3}
            rgb, a = self._draw(self.base_id)
            renders.append(rgb * a[:, None])
        node.type, node.params, node.children, node.frame_transform = backup
        vis = (renders[1] - renders[0])[:, :1]
        total = float(vis.sum())
        c = ((self.base - renders[0]) * (vis > 0)).sum(0) / max(total, 1e-9)
        return [round(float(x), 4) for x in np.clip(c, 0, 1)]

    def _try(self, node: Node, change: Callable[[], None], nid: str):
        """Measure an edit by applying it, rendering the base, and undoing it."""
        before = sum(self.mem.nodes[n].complexity for n in _render_reach(self.mem, self.base_id))
        guard = self._guard(nid)
        state = copy.deepcopy(node.__dict__)
        change()
        rgb, a = self._draw(self.base_id)
        after = sum(self.mem.nodes[n].complexity for n in _render_reach(self.mem, self.base_id))
        edited = copy.deepcopy(node.__dict__)
        node.__dict__.update(state)
        if after >= before:
            return None

        def apply() -> None:
            node.__dict__.update(copy.deepcopy(edited))
        return rgb * a[:, None] - self.base, apply, before - after, guard

    def _inline_single_children(self) -> None:
        """Replace a composition of one untransformed child by that child."""
        m = self.mem
        changed = True
        while changed:
            changed = False
            for nid in _render_reach(m, self.base_id):
                node = m.nodes[nid]
                if (node.type != "composition" or len(node.children) != 1
                        or node.frame_transform):
                    continue
                child = m.nodes[node.children[0]]
                child.interpretations.extend(
                    i for i in node.interpretations if i not in child.interpretations)
                if self.base_id == nid:
                    self.base_id = child.id
                for p in m.nodes.values():
                    p.children = [child.id if c == nid else c for c in p.children]
                changed = True
                break

    def _base_versions(self) -> List[_Base]:
        """Simplify the bottom layer step by step; returns simplest first.

        Within a tree of splits, repeatedly merging the least important
        part is ordinary decision-tree pruning and is well behaved.
        """
        full, versions = self.base, []

        def record() -> None:
            ids = _render_reach(self.mem, self.base_id)
            versions.append(_Base(
                self.base_id, {i: copy.deepcopy(self.mem.nodes[i].to_dict()) for i in ids},
                self.base, sum(self.mem.nodes[i].complexity for i in ids)))

        record()
        while self.mem.dims == 2:
            edits = self._propose_base_edits()
            if not edits:
                break
            gap = self.base - full
            best = min(edits, key=lambda e: self.model.cost(gap + e[0]) * e[3] / np.sqrt(e[2]))
            best[1]()
            self._inline_single_children()
            rgb, a = self._draw(self.base_id)
            self.base = rgb * a[:, None]
            record()
        if self.mem.nodes[self.base_id].type != "constant_color":
            mean = np.round(full.mean(axis=0), 4)
            node = Node(id=self.mem.new_id(), type="constant_color", params={"rgb": mean.tolist()},
                        complexity=BASE_COMPLEXITY["constant_color"])
            versions.append(_Base(node.id, {node.id: node.to_dict()},
                                  np.broadcast_to(mean, full.shape).astype(np.float32), 1))
        return versions[::-1]

    # -- the forgetting order ------------------------------------------------
    def _rank(self) -> List[Tuple[int, frozenset]]:
        """States from gist to intact: ``(base version, layers present)``."""
        n = len(self.layers)
        name = self.model.name
        fixed = None
        if name == "area":
            fixed = list(np.argsort(-self.W.sum(axis=1), kind="stable")) if n else []
        elif name == "recency":
            fixed = list(range(n))
        elif name == "random":
            fixed = list(self.rng.permutation(n))
        version, present = 0, []
        colors = self.C.copy()
        states = [(0, frozenset())]
        solved_at = 0
        while version + 1 < len(self.bases) or len(present) < n:
            options = []
            base = self.bases[version].rgb
            under, through = [], np.ones(self.X.size, np.float32)
            on = set(present)
            pic = base
            for i in range(n):
                under.append(pic)
                if i in on:
                    a = self.W[i][:, None]
                    pic = pic * (1 - a) + colors[i] * a
            gap = pic - self.ref
            now = self.model.cost(gap)
            users = {x for i in present for x in self.layers[i].reach}
            if fixed is None:
                for i in range(n - 1, -1, -1):
                    if i in on:
                        through = through * (1 - self.W[i])
                        continue
                    layer = self.layers[i]
                    d = (through * self.W[i])[:, None] * (colors[i] - under[i])
                    price = sum(self.mem.nodes[x].complexity for x in layer.reach
                                if x not in users) or 1
                    gain = (now - self.model.cost(gap + d)) * layer.guard
                    options.append((gain / price if gain > 0 else gain * price, -i, i))
            else:
                through = np.prod(1 - self.W[sorted(on)], axis=0) if on else through
                left = [i for i in fixed if i not in on]
                options = [(1e9 - k, 0, i) for k, i in enumerate(left)]
            # The baselines rank layers only; they restore the base from halfway on.
            base_may_grow = fixed is None or not options or len(on) >= n // 2
            if version + 1 < len(self.bases) and base_may_grow:
                nxt = self.bases[version + 1]
                d = through[:, None] * (nxt.rgb - base)
                gain = now - self.model.cost(gap + d)
                price = max(1, nxt.complexity - self.bases[version].complexity)
                options.append((gain / price if gain > 0 else gain * price, 1, -1))
            options.sort(reverse=True)
            if options[0][2] == -1:
                version += 1
                states.append((version, frozenset(present)))
                continue
            for _, _, i in options[: max(1, len(present) // 25)]:
                if i == -1:
                    break
                present.append(i)
            states.append((version, frozenset(present)))
            if len(present) >= 1.25 * solved_at + 1:
                solved_at = len(present)
                ids = sorted(present)
                new = self._solve(version, ids)
                if new is not None:
                    colors[ids] = new[1][:, None, :]
        return states

    def _solve(self, version: int, ids: List[int], W: Optional[np.ndarray] = None,
               pinned: Optional[Dict[int, np.ndarray]] = None):
        """Colors for the present layers that best imitate the full memory.

        ``W`` replaces the layers' opacities and ``pinned`` fixes the colors
        of some of them; both serve the experimental styles.
        """
        base = self.bases[version]
        node = base.nodes[base.root_id]
        own = node["type"] == "constant_color"
        if not all(self.layers[i].uniform for i in ids) or not (ids or own):
            return None
        W, pinned = self.W[ids] if W is None else W, pinned or {}
        cols = [pinned.get(i, self.C[i][0]) for i in ids]
        ridge = np.array([1e6 if i in pinned else 3e-3 for i in ids]) if pinned else 3e-3
        owner = [self.layers[i].leaf_id for i in ids]        # shared nodes share a color
        if own:
            W = np.concatenate([np.ones((1, W.shape[1]), np.float32), W])
            cols, owner = [base.rgb[0]] + cols, [base.root_id] + owner
            ridge = np.append(3e-3, ridge) if pinned else ridge
        new = np.round(solve_colors(
            self.ref, np.zeros_like(self.ref) if own else base.rgb, W,
            np.stack(cols).astype(np.float64), ridge=ridge, groups=owner), 4).astype(np.float32)
        return (new[0], new[1:]) if own else (None, new)

    def complexity(self, state: Tuple[int, frozenset]) -> int:
        version, present = state
        reach = {x for i in present for x in self.layers[i].reach}
        return (self.bases[version].complexity + sum(self.mem.nodes[x].complexity for x in reach)
                + (BASE_COMPLEXITY["composition"] if present else 0))

    def effort(self, state: Tuple[int, frozenset]) -> int:
        """Like :meth:`complexity`, but a shared node counts once per use.

        Budgets use this, so that sharing (which makes every occurrence but
        the first nearly free) does not make occurrences first to be lost.
        """
        version, present = state
        return (self.bases[version].complexity + (BASE_COMPLEXITY["composition"] if present else 0)
                + sum(self.mem.nodes[x].complexity for i in present for x in self.layers[i].reach))

    def lingering(self, state: Tuple[int, frozenset], budget: float, spread: float) -> Dict[int, float]:
        """Shapes that ``state`` has dropped but whose age is still below 1."""
        if self._arrival is None:
            self._arrival = np.full(len(self.layers), np.inf)
            for st in reversed(self.path):
                self._arrival[list(st[1])] = self.effort(st)
        old = ages(self._arrival, budget, spread)
        return {i: float(old[i]) for i, layer in enumerate(self.layers)
                if i not in state[1] and old[i] < 1.0
                and self.mem.nodes[layer.leaf_id].type in SHAPE_KINDS}

    def _wear(self, out: Memory, version: int, ids: List[int], age: Dict[int, float], ops):
        """Restyle the shapes of ``out``; returns all opacities and the colors of aged ones."""
        young: Dict[str, float] = {}         # a shared node is as young as its youngest use
        for i in ids:
            leaf = self.layers[i].leaf_id
            young[leaf] = min(young.get(leaf, 1.0), age.get(i, 0.0))
        for leaf, a in young.items():
            if a > 0.0:
                node = out.nodes[leaf]
                node.type, node.params, node.complexity = worn(node.type, node.params, a, ops)
        blurred = set()
        if "defocus" in ops:
            sigma = focus_loss(len(ids), len(self.layers), self.w / self.h)
            blurred = {leaf for leaf in young if out.nodes[leaf].type in SHAPE_KINDS}
            for leaf in blurred:
                node = out.nodes[leaf]
                node.type, node.params, node.complexity = defocused(node.type, node.params, sigma)
        W = self.W[ids].copy()
        first = self._solve(version, ids)
        pinned = {}
        for k, i in enumerate(ids):
            layer = self.layers[i]
            a = young[layer.leaf_id]
            if a > 0.0 or layer.leaf_id in blurred:
                W[k] = render_node(out, layer.child_id, self.X, self.Y)[1].reshape(-1)
            if a == 0.0:
                continue
            c = self.C[i][0] if first is None else first[1][k]
            pinned[i] = np.round(gray(c, a if "desaturate" in ops else 0.0), 4)
            out.nodes[layer.leaf_id].params["color"] = [float(v) for v in pinned[i]]
        return W, pinned

    def build(self, state: Tuple[int, frozenset], labels: List[Node],
              age: Optional[Dict[int, float]] = None, ops=frozenset()) -> Tuple[Memory, float]:
        """Assemble a standalone memory for one state, plus any lingering shapes."""
        version, present = state
        present = present | frozenset(age or ())
        base, ids = self.bases[version], sorted(present)
        out = Memory(root_id=base.root_id, nodes={}, dims=self.mem.dims)
        for d in base.nodes.values():
            out.add(Node.from_dict(copy.deepcopy(d)))
        for i in ids:
            for x in self.layers[i].reach:
                if x not in out.nodes:
                    out.add(Node.from_dict(copy.deepcopy(self.mem.nodes[x].to_dict())))
        rgb, C, W, pinned = base.rgb, self.C[ids], self.W[ids], None
        if ops and ids:
            W, pinned = self._wear(out, version, ids, age or {}, ops)
            for k, i in enumerate(ids):
                if i in pinned:
                    C[k] = pinned[i]
        solved = self._solve(version, ids, W, pinned)
        if solved is not None:
            if solved[0] is not None:
                out.nodes[base.root_id].params["rgb"] = [round(float(v), 4) for v in solved[0]]
                rgb = np.broadcast_to(solved[0], rgb.shape)
            for i, c in zip(ids, solved[1]):
                out.nodes[self.layers[i].leaf_id].params["color"] = [round(float(v), 4) for v in c]
            C = np.repeat(solved[1][:, None, :], self.X.size, axis=1)
        if ids:
            out._next = self.mem._next      # clear of every id in the source, labels included
            out.root_id = out.new_node(
                "composition", children=[base.root_id] + [self.layers[i].child_id for i in ids],
                interpretations=list(self.root_labels), complexity=BASE_COMPLEXITY["composition"]).id
        for label in labels:
            if label.id not in out.nodes:
                out.add(Node.from_dict(copy.deepcopy(label.to_dict())))
        _collect_garbage(out)
        return out, float(((self._paint(rgb, W, C) - self.ref) ** 2).mean())


def decay_series(memory: Memory, strengths: Sequence[float], *,
                 importance: str = DEFAULT_IMPORTANCE, seed: int = 0,
                 style: str = DEFAULT_STYLE, spread: float = DEFAULT_SPREAD) -> List[Memory]:
    """Return one decayed copy of ``memory`` per strength, in one pass.

    ``style`` and ``spread`` are experimental, see :mod:`agvm.styles`: instead
    of vanishing, shapes wear out over a span of ``spread`` budgets. Such a
    memory holds more shapes than one made with ``remove`` at the same strength.
    """
    ops = parse_style(style)
    if not 0.0 < spread < float("inf"):
        raise ValueError(f"spread must be a positive number, got {spread}")
    for s in strengths:
        if not 0.0 <= s <= 1.0:
            raise ValueError(f"strength must be between 0 and 1, got {s}")
    f = _Forgetter(_clone(memory), importance, seed)
    labels = [n for n in memory.nodes.values() if n.type == "interpretation"]
    limit, full = drawn_complexity(memory), f.effort(f.path[-1])
    # Splitting shared base nodes apart can inflate a state; skip those.
    states = [st for st in f.path if f.complexity(st) < limit]
    out: List[Memory] = []
    for s in strengths:
        budget = full * (1.0 - float(s)) ** 3 - 1e-9
        # The simplest state that still fills the budget; else leave it whole.
        state = next((st for st in states if f.effort(st) >= budget), None)
        if s == 0 or state is None:
            m, err = _clone(memory), 0.0
        else:
            late = f.lingering(state, budget, spread) if ops - {"defocus"} else None
            m, err = f.build(state, labels, late, ops)
        before, after = memory.total_complexity(), m.total_complexity()
        m.metrics = {k: v for k, v in memory.metrics.items()
                     if k not in ("mse", "psnr", "share", "shared_nodes")}
        m.metrics.update({"complexity_total": after, "node_count": len(m.nodes),
                          "decay_strength": s, "decay_importance": importance,
                          "decay_mse": err})
        extra = {"style": style, "spread": spread} if ops else {}
        if ops:
            m.metrics["decay_style"] = style
        m.log("decay", strength=s, importance=importance, before=before, after=after,
              mse_from_memory=err, **extra)
        out.append(m)
    return out


def apply_decay(memory: Memory, level: Optional[int] = None, *,
                strength: Optional[float] = None,
                importance: str = DEFAULT_IMPORTANCE, seed: int = 0,
                style: str = DEFAULT_STYLE, spread: float = DEFAULT_SPREAD) -> Memory:
    """Return a decayed copy of ``memory``.

    Give either ``strength`` in ``[0, 1]`` or an integer ``level`` from 1 to
    6, which is shorthand for ``strength = level / 6``.
    """
    if (level is None) == (strength is None):
        raise ValueError("give exactly one of level or strength")
    if strength is None:
        if not 1 <= int(level) <= MAX_LEVEL:  # type: ignore[arg-type]
            raise ValueError(f"decay level must be between 1 and {MAX_LEVEL}, got {level}")
        strength = int(level) / MAX_LEVEL      # type: ignore[arg-type]
    return decay_series(memory, [strength], importance=importance, seed=seed,
                        style=style, spread=spread)[0]
