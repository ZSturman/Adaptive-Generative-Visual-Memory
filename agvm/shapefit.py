"""Greedy, error-driven placement of shape layers.

Given a base prediction, repeatedly add the ellipse, triangle, rectangle or
soft blob that most reduces the (optionally importance-weighted) squared
error. For any proposed geometry the best color has a closed form, so only
geometry is searched: proposals are drawn where the remaining error is
large, then the best ones are refined by shrinking random perturbations.
Once shapes become small, several non-overlapping ones are placed per round.

The search idea (random proposals + hill climbing over simple shapes) is
the one popularised by Michael Fogleman's *primitive*; see
``docs/RELATED_WORK.md``. Everything is seeded and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .frame import build_grid
from .primitives import BASE_COMPLEXITY
from .shapes import SHAPE_KINDS, bounds, coverage, pixel_steps


@dataclass
class Shape:
    type: str
    geo: np.ndarray
    color: np.ndarray
    alpha: float = 1.0


@dataclass(frozen=True)
class Detail:
    """How much of an image the shape stage may describe."""
    shapes: int          # maximum number of shape layers
    lam: float           # error reduction demanded per unit of complexity
    grid: int            # finest working grid (long side, pixels)


DETAIL_LEVELS: Dict[str, Detail] = {
    "sketch": Detail(24, 1e-5, 64),
    "low": Detail(64, 4e-6, 80),
    "medium": Detail(160, 1e-6, 112),
    "high": Detail(400, 3e-7, 144),
    "ultra": Detail(900, 1e-7, 192),
}


_PROPOSALS = 360         # random shapes scored per round, over all kinds
_TRIES = 48              # perturbations per refinement pass
_POLISH = (0.2, 0.15, 0.1, 0.06)   # perturbation sizes of the final joint passes


def grid_size(width: int, height: int, long_side: int) -> Tuple[int, int]:
    s = long_side / float(max(width, height))
    return max(8, int(round(width * s))), max(8, int(round(height * s)))


class Canvas:
    """Target, prediction and weights on one working grid."""

    def __init__(self, target, base, weight, shapes: Sequence[Shape]):
        self.h, self.w = target.shape[:2]
        X, Y = build_grid(self.w, self.h)
        self.steps = pixel_steps(X, Y)
        self.px = max(2.0 / self.w, 2.0 / self.h)
        self.X = X.ravel().astype(np.float32)
        self.Y = Y.ravel().astype(np.float32)
        self.index = np.arange(self.w * self.h).reshape(self.h, self.w)
        self.t = target.reshape(-1, 3).astype(np.float32)
        self.base = base.reshape(-1, 3).astype(np.float32)
        wt = np.ones(self.t.shape[0]) if weight is None else weight.ravel()
        self.wt = (wt / wt.mean()).astype(np.float32)
        self.norm = 1.0 / (3.0 * self.t.shape[0])
        self.repaint(shapes)

    def window(self, kind: str, geo: np.ndarray):
        """Flat indices of the pixels that any of these shapes can touch.

        Returns ``slice(None)`` when cropping would not save much. Working
        on the window gives the same sums as the whole grid, far sooner.
        """
        if kind == "triangle":
            xs, ys = geo[:, 0::2], geo[:, 1::2]
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        else:
            box = np.array([bounds(kind, g) for g in geo])
            x0, x1 = box[:, 0].min(), box[:, 1].max()
            y0, y1 = box[:, 2].min(), box[:, 3].max()
        c0 = max(0, int(np.floor((x0 + 1) * self.w / 2)) - 2)
        c1 = min(self.w, int(np.ceil((x1 + 1) * self.w / 2)) + 2)
        r0 = max(0, int(np.floor((y0 + 1) * self.h / 2)) - 2)
        r1 = min(self.h, int(np.ceil((y1 + 1) * self.h / 2)) + 2)
        if (c1 - c0) * (r1 - r0) > 0.7 * self.index.size:
            return slice(None)
        return self.index[r0:max(r0, r1), c0:max(c0, c1)].ravel()

    def cover(self, kind: str, geo: np.ndarray, at=slice(None)) -> np.ndarray:
        return coverage(kind, geo[:, None, :].astype(np.float32),
                        self.X[at], self.Y[at], self.steps).astype(np.float32)

    def weights(self, shapes: Sequence[Shape]) -> np.ndarray:
        """Opacity of every shape at every pixel, ``(n, P)``."""
        W = np.zeros((len(shapes), self.X.size), np.float32)
        for row, s in zip(W, shapes):
            at = self.window(s.type, s.geo[None])
            row[at] = s.alpha * self.cover(s.type, s.geo[None], at)[0]
        return W

    def paint(self, s: Shape) -> None:
        at = self.window(s.type, s.geo[None])
        a = (s.alpha * self.cover(s.type, s.geo[None], at)[0])[:, None]
        self.p[at] = self.p[at] * (1 - a) + s.color.astype(np.float32) * a

    def repaint(self, shapes: Sequence[Shape]) -> None:
        self.p = self.base.copy()
        for s in shapes:
            self.paint(s)

    def error(self) -> float:
        return float((self.wt[:, None] * (self.t - self.p) ** 2).sum() * self.norm)

    def score(self, kind: str, geo: np.ndarray, alpha: np.ndarray):
        """Closed-form best color and error reduction for each proposal."""
        at = self.window(kind, geo)
        W = self.cover(kind, geo, at) * alpha[:, None].astype(np.float32)
        p, wt = self.p[at], self.wt[at][:, None]
        d = self.t[at] - p
        A = W @ (wt * np.concatenate([d, (d * p).sum(1, keepdims=True)], 1))
        B = (W * W) @ (wt * np.concatenate([p, (p * p).sum(1, keepdims=True),
                                            np.ones_like(wt)], 1))
        S = A[:, :3] + B[:, :3]                     # sum w(d + w p)
        den = np.maximum(B[:, 4], 1e-6)
        c = np.clip(S / den[:, None], 0.0, 1.0)
        gain = (2 * (c * S).sum(1) - (c * c).sum(1) * den - 2 * A[:, 3] - B[:, 3])
        # Shapes that barely touch the grid are numerically meaningless.
        return c, np.where(B[:, 4] < 0.5, -np.inf, gain * self.norm)


def solve_colors(target: np.ndarray, base: np.ndarray, weights: np.ndarray,
                 colors: np.ndarray, pixel_weight: Optional[np.ndarray] = None,
                 ridge: Union[float, np.ndarray] = 1e-3,
                 groups: Optional[Sequence] = None) -> np.ndarray:
    """Jointly re-solve layer colors for fixed layer opacities.

    ``weights`` is ``(n, P)`` with each layer's own alpha, bottom to top.
    Solves a ridge-regularised least-squares problem around ``colors``.
    Layers with the same ``groups`` label are constrained to one color.
    ``ridge`` may be given per layer; a very large value pins that color.
    """
    n, P = weights.shape
    vis = np.empty_like(weights)
    through = np.ones(P, dtype=weights.dtype)
    for i in range(n - 1, -1, -1):
        vis[i] = weights[i] * through
        through = through * (1.0 - weights[i])
    resid = target - base * through[:, None] - vis.T @ colors.astype(weights.dtype)
    member = None
    if groups is not None and len(set(groups)) < n:
        labels = {g: i for i, g in enumerate(dict.fromkeys(groups))}
        member = np.array([labels[g] for g in groups])
        merged = np.zeros((len(labels), P), dtype=vis.dtype)
        np.add.at(merged, member, vis)
        vis, n = merged, len(labels)
        if np.ndim(ridge):
            ridge = np.array([np.max(np.asarray(ridge)[member == i]) for i in range(n)])
    Vw = vis if pixel_weight is None else vis * pixel_weight
    G = (Vw @ vis.T).astype(np.float64)
    rhs = (Vw @ resid).astype(np.float64)
    G[np.diag_indices(n)] += ridge * P / 100.0
    step = np.linalg.solve(G, rhs)
    return np.clip(colors + (step if member is None else step[member]), 0.0, 1.0)


def _propose(rng, kind: str, n: int, centers: np.ndarray, smax: float, smin: float):
    size = np.exp(rng.uniform(np.log(smin), np.log(max(smax, smin * 1.5)), n))
    if kind == "triangle":
        ang = rng.uniform(0, 2 * np.pi, (n, 1)) + np.array([0, 2.094, 4.189])
        ang = ang + rng.normal(0, 0.5, (n, 3))
        rad = size[:, None] * 1.4 * np.exp(rng.normal(0, 0.45, (n, 3)))
        g = np.empty((n, 6))
        g[:, 0::2] = centers[:, :1] + rad * np.cos(ang)
        g[:, 1::2] = centers[:, 1:] + rad * np.sin(ang)
        return g
    ratio = np.exp(rng.normal(0, 0.6, n))
    g = np.stack([centers[:, 0], centers[:, 1], size * np.sqrt(ratio),
                  size / np.sqrt(ratio), rng.uniform(-np.pi / 2, np.pi / 2, n)], 1)
    if kind == "gaussian_blob":
        g[:, 2:4] *= 0.6
    return g


def _perturb(rng, kind: str, geo: np.ndarray, n: int, amount: float, smin: float):
    g = np.repeat(geo[None], n, axis=0)
    if kind == "triangle":
        extent = max(np.ptp(geo[0::2]), np.ptp(geo[1::2]), smin)
        noise = rng.normal(0, amount * extent, (n, 6))
        noise *= rng.random((n, 6)) < 0.6
        shift = rng.normal(0, amount * extent * 0.5, (n, 2))
        g += noise
        g[:, 0::2] += shift[:, :1]
        g[:, 1::2] += shift[:, 1:]
        return g
    g[:, 0] += rng.normal(0, amount * geo[2], n)
    g[:, 1] += rng.normal(0, amount * geo[3], n)
    g[:, 2:4] = np.clip(g[:, 2:4] * np.exp(rng.normal(0, amount, (n, 2))), smin * 0.5, 3.0)
    g[:, 4] += rng.normal(0, amount * 1.2, n)
    return g


def _overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def fit_shapes(
    views: Callable[[int], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    detail: Detail,
    *,
    kinds: Sequence[str] = SHAPE_KINDS,
    seed: int = 0,
    progress: Optional[Callable[[int, int], None]] = None,
) -> List[Shape]:
    """Place up to ``detail.shapes`` layers and return them bottom to top.

    ``views(long_side)`` returns ``(target, base_prediction, weight)`` arrays
    on a grid of that size; the fit moves to finer grids as shapes shrink.
    """
    bad = [k for k in kinds if k not in SHAPE_KINDS]
    if bad or not kinds:
        raise ValueError(f"unknown shape kinds {bad}; choose from {SHAPE_KINDS}")
    if detail.shapes <= 0:
        return []
    rng = np.random.default_rng(seed)
    stages = [(0, min(48, detail.grid)), (24, min(80, detail.grid)),
              (90, min(112, detail.grid)), (220, detail.grid)]
    shapes: List[Shape] = []
    stage, canvas, dry, since_solve = -1, None, 0, 0

    def resolve(cv: Canvas) -> None:
        if not shapes:
            return
        W = cv.weights(shapes)
        cols = solve_colors(cv.t, cv.base, W, np.stack([s.color for s in shapes]), cv.wt)
        for s, c in zip(shapes, cols):
            s.color = c
        cv.repaint(shapes)

    while len(shapes) < detail.shapes and dry < 3:
        k = len(shapes)
        want = max(i for i, (start, _) in enumerate(stages) if k >= start)
        if want != stage:
            if canvas is None or stages[want][1] != stages[stage][1]:
                canvas = Canvas(*views(stages[want][1]), shapes)
                resolve(canvas)
            stage = want
        cv = canvas
        err = (cv.wt[:, None] * (cv.t - cv.p) ** 2).sum(1).astype(np.float64)
        if err.sum() * cv.norm <= detail.lam * min(BASE_COMPLEXITY[x] for x in kinds):
            break       # not even a perfect layer could pay for itself
        smin = 0.9 * cv.px
        smax = max(1.0 / np.sqrt(1.0 + k / 5.0), 4 * smin)
        pool = []
        per_kind = max(24, _PROPOSALS // len(kinds))
        for kind in kinds:
            idx = rng.choice(err.size, per_kind, p=err / err.sum())
            ctr = np.stack([cv.X[idx], cv.Y[idx]], 1).astype(np.float64)
            ctr += rng.normal(0, cv.px, ctr.shape)
            geo = _propose(rng, kind, per_kind, ctr, smax, smin)
            alpha = np.where(rng.random(per_kind) < 0.7, 1.0, 0.6)
            col, gain = cv.score(kind, geo, alpha)
            net = gain - detail.lam * BASE_COMPLEXITY[kind]
            for i in np.argsort(-net)[:12]:
                pool.append((float(net[i]), kind, geo[i], col[i], float(alpha[i])))
        pool.sort(key=lambda t: -t[0])

        # Pick seeds for refinement: one while shapes are large, several
        # spatially disjoint ones later.
        batch = 1 if k < 10 else min(10, 1 + k // 8)
        seeds: list = []
        for cand in pool:
            if batch == 1:
                if len(seeds) < 5:
                    seeds.append(cand)
                continue
            box = bounds(cand[1], cand[2])
            if all(not _overlaps(box, bounds(s[1], s[2])) for s in seeds):
                seeds.append(cand)
            if len(seeds) >= batch:
                break

        refined = []
        for net, kind, geo, col, alpha in seeds:
            cost = detail.lam * BASE_COMPLEXITY[kind]
            for amount in (0.35, 0.2, 0.12, 0.07, 0.04):
                g = _perturb(rng, kind, geo, _TRIES, amount, smin)
                c, gain = cv.score(kind, g, np.full(_TRIES, alpha))
                i = int(np.argmax(gain))
                if gain[i] - cost > net:
                    net, geo, col = float(gain[i] - cost), g[i], c[i]
            refined.append((net, kind, geo, col, alpha))
        refined.sort(key=lambda t: -t[0])

        placed: list = []
        for net, kind, geo, col, alpha in refined[: 1 if batch == 1 else None]:
            box = bounds(kind, geo)
            if net <= 0 or any(_overlaps(box, b) for b in placed):
                continue
            if len(shapes) >= detail.shapes:
                break
            s = Shape(kind, geo, np.asarray(col, dtype=np.float64), alpha)
            shapes.append(s)
            cv.paint(s)
            placed.append(box)
        dry = 0 if placed else dry + 1
        since_solve += len(placed)
        if since_solve >= max(12, len(shapes) // 5):
            resolve(cv)
            since_solve = 0
        if progress is not None:
            progress(len(shapes), detail.shapes)

    if shapes:
        canvas = Canvas(*views(detail.grid), shapes)
        resolve(canvas)
        _prune(shapes, canvas, detail.lam)
        for amount in _POLISH:
            _polish(shapes, canvas, rng, amount)
            resolve(canvas)
    return shapes


def _polish(shapes: List[Shape], cv: Canvas, rng, amount: float, tries: int = 24) -> None:
    """Re-tune every shape's geometry with all the others held in place."""
    n, P = len(shapes), cv.t.shape[0]
    W = cv.weights(shapes)
    # Everything painted above layer i acts as  over[i] + through[i] * below.
    through = np.ones((n + 1, P), np.float32)
    over = np.zeros((n + 1, P, 3), np.float32)
    for i in range(n - 1, -1, -1):
        a, c = W[i], shapes[i].color.astype(np.float32)
        over[i] = over[i + 1] + (through[i + 1] * a)[:, None] * c
        through[i] = through[i + 1] * (1 - a)
    below = cv.base.copy()
    for i, s in enumerate(shapes):
        geo = np.concatenate([s.geo[None], _perturb(rng, s.type, s.geo, tries, amount, cv.px)])
        at = cv.window(s.type, geo)
        T, under, wt = through[i + 1][at], below[at], cv.wt[at]
        d = cv.t[at] - over[i + 1][at] - T[:, None] * under  # error without this layer
        w = cv.cover(s.type, geo, at) * s.alpha
        A = w @ ((wt * T)[:, None] * np.concatenate(
            [d, (d * under).sum(1, keepdims=True)], 1))
        B = (w * w) @ ((wt * T * T)[:, None] * np.concatenate(
            [under, (under * under).sum(1, keepdims=True),
             np.ones((len(T), 1), np.float32)], 1))
        S = A[:, :3] + B[:, :3]
        den = np.maximum(B[:, 4], 1e-6)
        col = np.clip(S / den[:, None], 0.0, 1.0)
        gain = 2 * (col * S).sum(1) - (col * col).sum(1) * den - 2 * A[:, 3] - B[:, 3]
        j = int(np.argmax(gain))
        if B[j, 4] > 1e-3 and gain[j] > gain[0]:
            s.geo, s.color = geo[j], col[j].astype(np.float64)
        else:
            j = 0
        a = w[j][:, None]
        below[at] = under * (1 - a) + s.color.astype(np.float32) * a
    cv.repaint(shapes)


def layer_removal_deltas(weights: np.ndarray, colors: np.ndarray, base: np.ndarray):
    """Change in the final composite caused by deleting each layer.

    Yields ``(i, delta)`` with ``delta`` of shape ``(P, 3)``. ``weights`` is
    ``(n, P)``; ``colors`` is ``(n, 3)`` or ``(n, P, 3)``.
    """
    n = weights.shape[0]
    under = [base]
    for i in range(n):
        a = weights[i][:, None]
        under.append(under[-1] * (1 - a) + colors[i] * a)
    through = np.ones(weights.shape[1], dtype=weights.dtype)
    for i in range(n - 1, -1, -1):
        yield i, (through * weights[i])[:, None] * (under[i] - colors[i])
        through = through * (1.0 - weights[i])


def _prune(shapes: List[Shape], cv: Canvas, lam: float) -> None:
    """Drop layers that later layers have made redundant."""
    for _ in range(3):
        if len(shapes) < 2:
            return
        W = cv.weights(shapes)
        C = np.stack([s.color for s in shapes]).astype(np.float32)
        r = cv.p - cv.t
        drop = []
        for i, d in layer_removal_deltas(W, C, cv.base):
            rise = float((cv.wt[:, None] * (2 * r * d + d * d)).sum() * cv.norm)
            if rise < lam * BASE_COMPLEXITY[shapes[i].type]:
                drop.append((rise, i))
        if not drop:
            return
        # Removing many at once can interact; take the cheapest half.
        for _, i in sorted(sorted(drop)[: max(1, len(drop) // 2)], key=lambda t: -t[1]):
            del shapes[i]
        cv.repaint(shapes)
