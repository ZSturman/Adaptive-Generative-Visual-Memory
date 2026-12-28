"""Analytical fitters for whole-region primitives.

Each fitter takes ``(target, X, Y, mask)`` on a small axis-aligned working
grid and returns a :class:`Candidate` or ``None``. Periodic fitters exploit
the fact that their masks are products of a function of ``x`` and a function
of ``y``: every frequency/phase pair is scored at once from a few matrix
products instead of re-rendering the pattern for each one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .primitives import BASE_COMPLEXITY, bilinear_upsample


@dataclass
class Candidate:
    """A scored proposal: how a node would be added to a memory."""
    type: str
    params: Dict[str, Any]
    predicted: np.ndarray            # (H, W, 3) float in [0, 1]
    complexity: int
    # Colors for the two constant children of a threshold candidate.
    child_colors: Tuple = field(default_factory=tuple)


def masked_mse(target: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    return float(((target - pred) ** 2)[mask].mean())


def _mean_color(target, mask):
    return target[mask].mean(axis=0) if mask.any() else np.zeros(3)


def _two_class(target, mask, parity_mask):
    m_a, m_b = mask & parity_mask, mask & ~parity_mask
    a = _mean_color(target, m_a) if m_a.any() else _mean_color(target, mask)
    b = _mean_color(target, m_b) if m_b.any() else a
    return a, b, np.where(parity_mask[..., None], a, b)


def _split_gain(Sa, na, S, n):
    """Variance explained by a two-class split (larger is better)."""
    nb = n - na
    Sb = S - Sa
    ga = np.where(na > 0.5, (Sa ** 2).sum(-1) / np.maximum(na, 1e-9), 0.0)
    gb = np.where(nb > 0.5, (Sb ** 2).sum(-1) / np.maximum(nb, 1e-9), 0.0)
    return ga + gb


def _pick(gain: np.ndarray, fuss: Optional[np.ndarray] = None):
    """Index of the maximum gain.

    Many parameter values can partition the coarse working grid identically
    yet diverge at full size. Among such ties prefer the lowest ``fuss``
    (roundest numbers), then the middle of the tied range.
    """
    g = np.where(np.isfinite(gain), gain, -np.inf)
    tied = g >= g.max() - 1e-9 * max(1.0, abs(float(g.max())))
    if fuss is not None:
        tied &= fuss <= fuss[tied].min()
    hits = np.flatnonzero(tied.ravel())
    return np.unravel_index(int(hits[(len(hits) - 1) // 2]), gain.shape)


def _fuss(values: np.ndarray) -> np.ndarray:
    """0 for integers, 1 for halves, 2 for quarters, 3 for anything else."""
    out = np.full(values.shape, 3)
    for score, step in ((2, 0.25), (1, 0.5), (0, 1.0)):
        out[np.abs(values / step - np.round(values / step)) < 1e-9] = score
    return out


def fit_constant_color(target, X, Y, mask) -> Optional[Candidate]:
    c = _mean_color(target, mask)
    return Candidate("constant_color", {"rgb": c.tolist()},
                     np.broadcast_to(c, target.shape).copy(),
                     BASE_COMPLEXITY["constant_color"])


def fit_linear_gradient(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 8:
        return None
    A = np.stack([np.ones(int(mask.sum())), X[mask], Y[mask]], axis=1)
    sol, *_ = np.linalg.lstsq(A, target[mask], rcond=None)
    c0, cx, cy = sol
    pred = np.clip(c0 + cx * X[..., None] + cy * Y[..., None], 0.0, 1.0)
    return Candidate("linear_gradient",
                     {"c0": c0.tolist(), "cx": cx.tolist(), "cy": cy.tolist()},
                     pred, BASE_COMPLEXITY["linear_gradient"])


def _two_color_field(w, target, mask):
    """Least-squares ``far + (near - far) * w``; returns colors and prediction."""
    wm, t = w[mask], target[mask]
    wc = wm - wm.mean()
    a = (wc @ (t - t.mean(axis=0))) / max(float(wc @ wc), 1e-12)
    far = t.mean(axis=0) - a * wm.mean()
    near = far + a
    return near, far, np.clip(far + a * w[..., None], 0.0, 1.0)


def fit_radial_gradient(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 32:
        return None
    lum = target.mean(axis=-1)
    dev = np.where(mask, np.abs(lum - lum[mask].mean()), 0.0)
    if dev.max() < 1e-6:
        return None
    idx = np.unravel_index(np.argmax(dev), dev.shape)
    w2 = np.where(dev >= 0.7 * dev.max(), dev, 0.0)
    centers = [(float(X[idx]), float(Y[idx])),
               (float((w2 * X).sum() / w2.sum()), float((w2 * Y).sum() / w2.sum()))]

    def trial(cx, cy, s):
        w = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * s * s))
        near, far, pred = _two_color_field(w, target, mask)
        return masked_mse(target, pred, mask), (cx, cy, s), near, far, pred

    best = min((trial(cx, cy, s) for cx, cy in centers
                for s in (0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.75)),
               key=lambda t: t[0])
    step = 0.08
    for _ in range(4):
        cx, cy, s = best[1]
        for ddx, ddy, ds in ((step, 0, 1), (-step, 0, 1), (0, step, 1), (0, -step, 1),
                             (0, 0, 1 + 2 * step), (0, 0, 1 / (1 + 2 * step))):
            t = trial(cx + ddx, cy + ddy, float(np.clip(s * ds, 0.03, 2.0)))
            if t[0] < best[0]:
                best = t
        step *= 0.6
    _, (cx, cy, s), near, far, pred = best
    return Candidate("radial_gradient",
                     {"center": [cx, cy], "sigma": s,
                      "color_center": near.tolist(), "color_far": far.tolist()},
                     pred, BASE_COMPLEXITY["radial_gradient"])


def _bands(coord: np.ndarray, freqs, phases, min_edges: int
           ) -> Tuple[np.ndarray, np.ndarray]:
    """Parity rows for every (frequency, phase) pair along one axis.

    Pairs showing fewer than ``min_edges`` transitions are left out: a
    "periodic" pattern that never repeats is really a threshold.
    """
    fp = np.array([(f, p) for f in freqs for p in phases], dtype=np.float64)
    rows = np.floor(fp[:, :1] * coord[None, :] + fp[:, 1:]).astype(np.int64) & 1
    keep = np.abs(np.diff(rows, axis=1)).sum(axis=1) >= min_edges
    return fp[keep], rows[keep].astype(np.float64)


def _refined(fp, freq_step, phase_step):
    f, p = fp
    freqs = np.unique(np.clip(f + freq_step * np.arange(-4, 5), 0.5, None))
    return freqs, (p + phase_step * np.arange(-3, 4)) % 1.0


def fit_checkerboard(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 32:
        return None
    xs, ys = X[0], Y[:, 0]
    M = np.concatenate([target * mask[..., None], mask[..., None]], axis=-1)  # rgb + count
    tot = M.sum(axis=(0, 1))

    def search(fx, px, fy, py):
        kx, A = _bands(xs, fx, px, 1)
        ky, B = _bands(ys, fy, py, 1)
        col, row = M.sum(axis=0), M.sum(axis=1)
        a, b = A @ col, B @ row                                   # (Kx,4), (Ky,4)
        ab = np.einsum("kh,hwc->kwc", B, M)
        ab = np.einsum("kwc,jw->kjc", ab, A)                       # (Ky,Kx,4)
        even = tot - a[None] - b[:, None] + 2.0 * ab               # parity == 0
        gain = _split_gain(even[..., :3], even[..., 3], tot[:3], tot[3])
        fuss_x, fuss_y = _fuss(kx).sum(1), _fuss(ky).sum(1)
        i, j = _pick(gain, fuss_x[None] + fuss_y[:, None])
        return kx[j], ky[i]

    freqs, phases = np.arange(0.5, 16.01, 0.25), (0.0, 0.25, 0.5, 0.75)
    kx, ky = search(freqs, phases, freqs, phases)
    fx, px = _refined(kx, 0.05, 0.0625)
    fy, py = _refined(ky, 0.05, 0.0625)
    kx, ky = search(fx, px, fy, py)
    parity = (np.floor(kx[0] * X + kx[1]).astype(np.int64)
              + np.floor(ky[0] * Y + ky[1]).astype(np.int64)) & 1
    a, b, pred = _two_class(target, mask, parity == 0)
    return Candidate("checkerboard",
                     {"fx": float(kx[0]), "fy": float(ky[0]),
                      "phase_x": float(kx[1]), "phase_y": float(ky[1]),
                      "color_a": a.tolist(), "color_b": b.tolist()},
                     pred, BASE_COMPLEXITY["checkerboard"])


def fit_square_wave(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 32:
        return None
    M = np.concatenate([target * mask[..., None], mask[..., None]], axis=-1)
    tot = M.sum(axis=(0, 1))
    best = None
    for axis, coord, line in (("x", X[0], M.sum(axis=0)), ("y", Y[:, 0], M.sum(axis=1))):
        freqs, phases = np.arange(0.5, 32.01, 0.25), np.arange(8) / 8.0
        for stage in range(2):
            fp, P = _bands(coord, freqs, phases, 2)
            even = (1.0 - P) @ line
            gain = _split_gain(even[:, :3], even[:, 3], tot[:3], tot[3])
            i = _pick(gain, _fuss(fp).sum(1))[0]
            freqs, phases = _refined(fp[i], 0.05, 0.03125)
        if best is None or gain[i] > best[0] + 1e-9:
            best = (gain[i], axis, float(fp[i, 0]), float(fp[i, 1]))
    _, axis, f, phase = best
    coord = X if axis == "x" else Y
    a, b, pred = _two_class(target, mask, (np.floor(f * coord + phase).astype(np.int64) & 1) == 0)
    return Candidate("square_wave",
                     {"axis": axis, "frequency": f, "phase": phase,
                      "color_a": a.tolist(), "color_b": b.tolist()},
                     pred, BASE_COMPLEXITY["square_wave"])


def fit_dot_grid(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 64:
        return None
    xs, ys = X[0], Y[:, 0]
    m = mask.astype(np.float64)
    T = target * m[..., None]
    n, St = m.sum(), T.sum(axis=(0, 1))

    def profile(coord, spacing, offsets, sigma):
        r = (coord[None, :] - offsets[:, None]) / spacing
        d = ((r + 0.5) % 1.0 - 0.5) * spacing
        return np.exp(-d * d / (2.0 * sigma * sigma))

    def search(spacings, ratios, offx, offy):
        best = (-1.0,)
        for sp in spacings:
            for ratio in ratios:
                gx = profile(xs, sp, offx * sp, sp * ratio)
                gy = profile(ys, sp, offy * sp, sp * ratio)
                Sw = gy @ m @ gx.T
                Sww = (gy ** 2) @ m @ (gx ** 2).T
                Swt = np.stack([gy @ T[..., c] @ gx.T for c in range(3)], axis=-1)
                cov = Swt - Sw[..., None] * St / n
                gain = (cov ** 2).sum(-1) / np.maximum(Sww - Sw ** 2 / n, 1e-9)
                i, j = _pick(gain)
                if gain[i, j] > best[0] + 1e-9:
                    best = (gain[i, j], sp, ratio, offx[j], offy[i])
        return best

    off = np.arange(8) / 8.0
    _, sp, ratio, ox, oy = search(np.linspace(0.08, 0.6, 27), (0.1, 0.16, 0.25, 0.36), off, off)
    fine = np.arange(-3, 4) / 32.0
    _, sp, ratio, ox, oy = search(sp + 0.003 * np.arange(-4, 5),
                                  ratio * np.array([0.8, 0.9, 1.0, 1.12, 1.25]),
                                  ox + fine, oy + fine)
    sigma = sp * ratio
    rx = ((X - ox * sp) / sp + 0.5) % 1.0 - 0.5
    ry = ((Y - oy * sp) / sp + 0.5) % 1.0 - 0.5
    w = np.exp(-((rx * sp) ** 2 + (ry * sp) ** 2) / (2.0 * sigma * sigma))
    near, far, _ = _two_color_field(w, target, mask)
    near, far = np.clip(near, 0, 1), np.clip(far, 0, 1)
    pred = far + (near - far) * w[..., None]
    return Candidate("dot_grid",
                     {"spacing": [float(sp)] * 2, "offset": [float(ox * sp), float(oy * sp)],
                      "sigma": float(sigma), "color_dot": near.tolist(), "color_bg": far.tolist()},
                     pred, BASE_COMPLEXITY["dot_grid"])


def fit_axis_threshold(target, X, Y, mask) -> Optional[Candidate]:
    """Best horizontal/vertical split into two constant halves."""
    if mask.sum() < 16:
        return None
    M = np.concatenate([target * mask[..., None], mask[..., None]], axis=-1)
    tot = M.sum(axis=(0, 1))
    best = None
    for axis, coord, line in (("x", X[0], M.sum(axis=0)), ("y", Y[:, 0], M.sum(axis=1))):
        if coord.size < 2:
            continue
        cum = np.cumsum(line, axis=0)[:-1]                 # everything below each cut
        gain = _split_gain(cum[:, :3], cum[:, 3], tot[:3], tot[3])
        i = _pick(gain)[0]
        if best is None or gain[i] > best[0] + 1e-9:
            best = (gain[i], axis, float(0.5 * (coord[i] + coord[i + 1])))
    if best is None:
        return None
    _, axis, t = best
    a, b, pred = _two_class(target, mask, (X if axis == "x" else Y) >= t)
    return Candidate("axis_threshold", {"axis": axis, "t": t}, pred,
                     BASE_COMPLEXITY["axis_threshold"], (a.tolist(), b.tolist()))


def fit_line_threshold(target, X, Y, mask) -> Optional[Candidate]:
    """Best oblique split into two constant halves."""
    if mask.sum() < 16:
        return None
    xm, ym, t = X[mask], Y[mask], target[mask]
    S, n = t.sum(axis=0), float(len(t))

    def search(thetas, offsets):
        best = (-1.0, 0.0, 0.0)
        for th in thetas:
            proj = np.cos(th) * xm + np.sin(th) * ym
            order = np.argsort(proj)
            ps = proj[order]
            cum = np.cumsum(t[order], axis=0)
            cs = offsets(ps)
            k = np.searchsorted(ps, cs)
            ok = (k > 0) & (k < len(ps))
            if not ok.any():
                continue
            k, cs = k[ok], cs[ok]
            gain = _split_gain(cum[k - 1], k.astype(np.float64), S, n)
            i = _pick(gain)[0]
            if gain[i] > best[0] + 1e-9:
                best = (gain[i], float(th), float(cs[i]))
        return best

    def cuts(count):
        return lambda ps: np.linspace(ps[0], ps[-1], count)[1:-1]

    _, th, _ = search(np.linspace(0, np.pi, 24, endpoint=False), cuts(41))
    _, th, c = search(th + np.radians(np.arange(-7, 8)), cuts(161))
    nx, ny = float(np.cos(th)), float(np.sin(th))
    a, b, pred = _two_class(target, mask, (nx * X + ny * Y) >= c)
    return Candidate("line_threshold", {"nx": nx, "ny": ny, "c": c}, pred,
                     BASE_COMPLEXITY["line_threshold"], (a.tolist(), b.tolist()))


def fit_low_freq_field(target, X, Y, mask, grid: int = 8) -> Candidate:
    """Always-available fallback: a small color grid, bilinearly upsampled.

    The grid values are solved by (lightly regularized) least squares
    against the actual bilinear basis rather than taken as cell averages.
    """
    def basis(coord):
        u = np.clip((coord + 1.0) * 0.5 * (grid - 1), 0, grid - 1)
        i0 = np.minimum(np.floor(u).astype(int), grid - 2)
        B = np.zeros((coord.size, grid))
        B[np.arange(coord.size), i0] = 1.0 - (u - i0)
        B[np.arange(coord.size), i0 + 1] = u - i0
        return B

    Bx, By = basis(X[0]), basis(Y[:, 0])
    full = np.einsum("hi,wj->hwij", By, Bx).reshape(X.shape + (grid * grid,))
    A = full[mask]
    mean = _mean_color(target, mask)
    ridge = 1e-3 * max(1.0, A.shape[0] / (grid * grid))
    sol = np.linalg.solve(A.T @ A + ridge * np.eye(grid * grid),
                          A.T @ (target[mask] - mean)) + mean
    values = np.clip(sol, 0.0, 1.0).reshape(grid, grid, 3)
    return Candidate("low_freq_field", {"values": values.tolist(), "grid": grid},
                     np.clip(bilinear_upsample(values, X, Y), 0.0, 1.0), grid * grid)


PRIMARY_FITTERS: Tuple[Callable[..., Optional[Candidate]], ...] = (
    fit_constant_color,
    fit_linear_gradient,
    fit_radial_gradient,
    fit_checkerboard,
    fit_square_wave,
    fit_dot_grid,
    fit_axis_threshold,
    fit_line_threshold,
)
