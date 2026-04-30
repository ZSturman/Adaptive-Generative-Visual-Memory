"""Adaptive encoder.

The encoder fits a small library of generative primitives to an input
image, scores each fit with an MDL-style ``MSE + λ * complexity`` cost,
optionally recurses on threshold splits (nested compositional
explanation), and writes the best explanation into a :class:`Memory`.

Design notes:

* All fitting happens on a single relative-frame coordinate grid sized
  to the input image; "regions" are expressed via boolean masks rather
  than cropped sub-images, so child nodes naturally render over the
  parent frame and threshold nodes simply clip them. This keeps every
  saved parameter relative-frame even inside nested splits.
* No external models, no learned weights. Every fit is analytical
  (closed-form least squares or a bounded sweep over a small candidate
  set).
* The encoder never emits semantic labels. Concept-style names are
  added separately by :mod:`agvm.update`.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .frame import build_grid
from .memory import Memory, Node, new_id
from .primitives import BASE_COMPLEXITY, REGISTRY


# ---------------------------------------------------------------------------
# image loading

def load_image_rgb(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) / 255.0 if img.dtype == np.uint8 else img.astype(np.float64)


# ---------------------------------------------------------------------------
# fit candidate container


@dataclass
class Candidate:
    """A scored proposal: how a node would be added to a memory."""
    type: str
    params: Dict[str, Any]
    predicted: np.ndarray            # (H, W, 3) float in [0,1]
    complexity: int
    children: List[str] = None       # type: ignore[assignment]

    def __post_init__(self):
        if self.children is None:
            self.children = []


def _masked_mse(target: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    diff = (target - pred) ** 2
    return float(diff[mask].mean())


def _score(mse: float, complexity: int, lam: float = 1e-4) -> float:
    return mse + lam * complexity


# ---------------------------------------------------------------------------
# primitive fitters
# Each takes (target, X, Y, mask) and returns a Candidate or None.


def _mean_color(target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros(3)
    return target[mask].mean(axis=0)


def fit_constant_color(target, X, Y, mask) -> Optional[Candidate]:
    color = _mean_color(target, mask)
    pred = np.broadcast_to(color, target.shape).copy()
    return Candidate(
        type="constant_color",
        params={"rgb": color.tolist()},
        predicted=pred,
        complexity=BASE_COMPLEXITY["constant_color"],
    )


def fit_linear_gradient(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 8:
        return None
    xs = X[mask]
    ys = Y[mask]
    A = np.stack([np.ones_like(xs), xs, ys], axis=1)  # (N, 3)
    coefs = np.zeros((3, 3))                          # rows: R, G, B; cols: c0, cx, cy
    for ch in range(3):
        b = target[..., ch][mask]
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        coefs[ch] = sol
    c0 = coefs[:, 0]
    cx = coefs[:, 1]
    cy = coefs[:, 2]
    pred = c0 + cx * X[..., None] + cy * Y[..., None]
    pred = np.clip(pred, 0.0, 1.0)
    return Candidate(
        type="linear_gradient",
        params={"c0": c0.tolist(), "cx": cx.tolist(), "cy": cy.tolist()},
        predicted=pred,
        complexity=BASE_COMPLEXITY["linear_gradient"],
    )


def fit_radial_gradient(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 32:
        return None
    lum = target.mean(axis=-1)
    # weight peak toward extreme luminance (either bright or dark)
    avg = lum[mask].mean()
    deviation = np.abs(lum - avg)
    deviation = np.where(mask, deviation, -1.0)
    idx = np.unravel_index(np.argmax(deviation), deviation.shape)
    cx, cy = float(X[idx]), float(Y[idx])
    best: Optional[Candidate] = None
    best_score = float("inf")
    for sigma in (0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.75):
        d2 = (X - cx) ** 2 + (Y - cy) ** 2
        w = np.exp(-d2 / (2.0 * sigma * sigma))
        # per-channel LSQ: target = c_far + (c_center - c_far) * w
        c_center = np.zeros(3)
        c_far = np.zeros(3)
        for ch in range(3):
            t = target[..., ch][mask]
            wm = w[mask]
            A = np.stack([wm, np.ones_like(wm)], axis=1)
            sol, *_ = np.linalg.lstsq(A, t, rcond=None)
            a, b = sol  # target = a*w + b -> c_center = a + b, c_far = b
            c_center[ch] = a + b
            c_far[ch] = b
        pred = np.clip(c_far + (c_center - c_far) * w[..., None], 0.0, 1.0)
        m = _masked_mse(target, pred, mask)
        s = _score(m, BASE_COMPLEXITY["radial_gradient"])
        if s < best_score:
            best_score = s
            best = Candidate(
                type="radial_gradient",
                params={
                    "center": [cx, cy],
                    "sigma": sigma,
                    "color_center": c_center.tolist(),
                    "color_far": c_far.tolist(),
                },
                predicted=pred,
                complexity=BASE_COMPLEXITY["radial_gradient"],
            )
    return best


def _two_class_fit(target, mask, parity_mask) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (color_a, color_b, predicted) given a parity boolean mask.

    color_a applies where parity_mask & mask is True (parity=0 region),
    color_b where ~parity_mask & mask is True.
    """
    m_a = mask & parity_mask
    m_b = mask & ~parity_mask
    color_a = target[m_a].mean(axis=0) if m_a.any() else _mean_color(target, mask)
    color_b = target[m_b].mean(axis=0) if m_b.any() else color_a
    pred = np.where(parity_mask[..., None], color_a, color_b)
    return color_a, color_b, pred


def fit_checkerboard(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 32:
        return None
    best: Optional[Candidate] = None
    best_score = float("inf")
    # Coarse integer (fx, fy) sweep + a small fractional refinement around
    # the best to handle non-integer cycle counts across the image.
    coarse_freqs = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
    phases = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5))
    coarse_best = None
    coarse_best_score = float("inf")
    for fx in coarse_freqs:
        for fy in coarse_freqs:
            for px, py in phases:
                parity = (np.floor(fx * X + px).astype(np.int64)
                          + np.floor(fy * Y + py).astype(np.int64)) & 1
                pmask = parity == 0
                ca, cb, pred = _two_class_fit(target, mask, pmask)
                m = _masked_mse(target, pred, mask)
                s = _score(m, BASE_COMPLEXITY["checkerboard"])
                if s < coarse_best_score:
                    coarse_best_score = s
                    coarse_best = (float(fx), float(fy), px, py)
    if coarse_best is None:
        return None
    fx0, fy0, px0, py0 = coarse_best
    for fx in np.linspace(max(0.5, fx0 - 1.0), fx0 + 1.0, 11):
        for fy in np.linspace(max(0.5, fy0 - 1.0), fy0 + 1.0, 11):
            for px, py in phases:
                parity = (np.floor(fx * X + px).astype(np.int64)
                          + np.floor(fy * Y + py).astype(np.int64)) & 1
                pmask = parity == 0
                ca, cb, pred = _two_class_fit(target, mask, pmask)
                m = _masked_mse(target, pred, mask)
                s = _score(m, BASE_COMPLEXITY["checkerboard"])
                if s < best_score:
                    best_score = s
                    best = Candidate(
                        type="checkerboard",
                        params={
                            "fx": float(fx), "fy": float(fy),
                            "phase_x": px, "phase_y": py,
                            "color_a": ca.tolist(), "color_b": cb.tolist(),
                        },
                        predicted=pred,
                        complexity=BASE_COMPLEXITY["checkerboard"],
                    )
    return best


def fit_square_wave(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 32:
        return None
    best: Optional[Candidate] = None
    best_score = float("inf")
    # Coarse integer pass + a fractional refinement pass per axis around the
    # best integer frequency. Stripe images often have a non-integer number
    # of cycles across the image width, so an integer-only sweep can drift.
    for axis, coord in (("x", X), ("y", Y)):
        coarse_freqs = np.arange(1, 33, dtype=np.float64)
        phases = (0.0, 0.25, 0.5, 0.75)
        coarse_best = None
        coarse_best_score = float("inf")
        for f in coarse_freqs:
            for phase in phases:
                parity = np.floor(f * coord + phase).astype(np.int64) & 1
                pmask = parity == 0
                ca, cb, pred = _two_class_fit(target, mask, pmask)
                m = _masked_mse(target, pred, mask)
                s = _score(m, BASE_COMPLEXITY["square_wave"])
                if s < coarse_best_score:
                    coarse_best_score = s
                    coarse_best = (float(f), phase, ca, cb, pred, m)
        # fine refinement around the best integer
        if coarse_best is not None:
            f0 = coarse_best[0]
            for f in np.linspace(max(0.5, f0 - 1.0), f0 + 1.0, 41):
                for phase in np.linspace(0.0, 1.0, 8, endpoint=False):
                    parity = np.floor(f * coord + phase).astype(np.int64) & 1
                    pmask = parity == 0
                    ca, cb, pred = _two_class_fit(target, mask, pmask)
                    m = _masked_mse(target, pred, mask)
                    s = _score(m, BASE_COMPLEXITY["square_wave"])
                    if s < best_score:
                        best_score = s
                        best = Candidate(
                            type="square_wave",
                            params={
                                "axis": axis, "frequency": float(f), "phase": float(phase),
                                "color_a": ca.tolist(), "color_b": cb.tolist(),
                            },
                            predicted=pred,
                            complexity=BASE_COMPLEXITY["square_wave"],
                        )
    return best


def fit_dot_grid(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 64:
        return None
    best: Optional[Candidate] = None
    best_score = float("inf")
    spacings = list(np.linspace(0.08, 0.5, 16))
    for spacing in spacings:
        for offset in ((0.0, 0.0), (spacing / 2, spacing / 2)):
            sigma = spacing / 4.0
            ox, oy = offset
            rx = ((X - ox) / spacing + 0.5) % 1.0 - 0.5
            ry = ((Y - oy) / spacing + 0.5) % 1.0 - 0.5
            d2 = (rx * spacing) ** 2 + (ry * spacing) ** 2
            w = np.exp(-d2 / (2.0 * sigma * sigma))
            # LSQ per channel: target = c_dot * w + c_bg * (1-w)? Use same form
            # pred = c_bg + (c_dot - c_bg)*w
            c_dot = np.zeros(3)
            c_bg = np.zeros(3)
            for ch in range(3):
                wm = w[mask]
                t = target[..., ch][mask]
                A = np.stack([wm, np.ones_like(wm)], axis=1)
                sol, *_ = np.linalg.lstsq(A, t, rcond=None)
                a, b = sol
                c_dot[ch] = np.clip(a + b, 0, 1)
                c_bg[ch] = np.clip(b, 0, 1)
            pred = np.clip(c_bg + (c_dot - c_bg) * w[..., None], 0.0, 1.0)
            m = _masked_mse(target, pred, mask)
            s = _score(m, BASE_COMPLEXITY["dot_grid"])
            if s < best_score:
                best_score = s
                best = Candidate(
                    type="dot_grid",
                    params={
                        "spacing": [spacing, spacing],
                        "offset": [ox, oy],
                        "sigma": sigma,
                        "color_dot": c_dot.tolist(),
                        "color_bg": c_bg.tolist(),
                    },
                    predicted=pred,
                    complexity=BASE_COMPLEXITY["dot_grid"],
                )
    return best


def fit_axis_threshold_constants(target, X, Y, mask) -> Optional[Candidate]:
    """Best y/x threshold with two ConstantColor halves (no recursion)."""
    if mask.sum() < 16:
        return None
    best: Optional[Candidate] = None
    best_score = float("inf")
    for axis, coord in (("x", X), ("y", Y)):
        cmin, cmax = coord[mask].min(), coord[mask].max()
        for t in np.linspace(cmin + 0.05, cmax - 0.05, 21):
            pmask = coord >= t
            ca, cb, pred = _two_class_fit(target, mask, pmask)
            m = _masked_mse(target, pred, mask)
            # complexity = threshold + 2 children + composition implicit
            comp = BASE_COMPLEXITY["axis_threshold"] + 2 * BASE_COMPLEXITY["constant_color"]
            s = _score(m, comp)
            if s < best_score:
                best_score = s
                best = Candidate(
                    type="axis_threshold",
                    params={"axis": axis, "t": float(t),
                            "_pos_rgb": ca.tolist(), "_neg_rgb": cb.tolist()},
                    predicted=pred,
                    complexity=BASE_COMPLEXITY["axis_threshold"],
                )
    return best


def fit_line_threshold_constants(target, X, Y, mask) -> Optional[Candidate]:
    if mask.sum() < 16:
        return None
    best: Optional[Candidate] = None
    best_score = float("inf")
    for theta in np.linspace(0.0, np.pi, 9)[:-1]:
        nx = float(np.cos(theta))
        ny = float(np.sin(theta))
        proj = nx * X + ny * Y
        cmin, cmax = proj[mask].min(), proj[mask].max()
        for c in np.linspace(cmin + 0.05, cmax - 0.05, 13):
            pmask = proj >= c
            ca, cb, pred = _two_class_fit(target, mask, pmask)
            m = _masked_mse(target, pred, mask)
            comp = BASE_COMPLEXITY["line_threshold"] + 2 * BASE_COMPLEXITY["constant_color"]
            s = _score(m, comp)
            if s < best_score:
                best_score = s
                best = Candidate(
                    type="line_threshold",
                    params={"nx": nx, "ny": ny, "c": float(c),
                            "_pos_rgb": ca.tolist(), "_neg_rgb": cb.tolist()},
                    predicted=pred,
                    complexity=BASE_COMPLEXITY["line_threshold"],
                )
    return best


def fit_low_freq_field(target, X, Y, mask, grid: int = 8) -> Candidate:
    """Always-available coarse-grid fallback.

    The image is downsampled into a ``grid x grid`` average grid
    (respecting the mask). Rendering bilinearly upsamples it back. The
    saved values are independent of pixel size.
    """
    H, W = target.shape[:2]
    values = np.zeros((grid, grid, 3), dtype=np.float64)
    for i in range(grid):
        y0 = int(i * H / grid)
        y1 = max(int((i + 1) * H / grid), y0 + 1)
        for j in range(grid):
            x0 = int(j * W / grid)
            x1 = max(int((j + 1) * W / grid), x0 + 1)
            cell = target[y0:y1, x0:x1]
            cmask = mask[y0:y1, x0:x1]
            if cmask.any():
                values[i, j] = cell[cmask].mean(axis=0)
            else:
                values[i, j] = _mean_color(target, mask)
    # render predicted by upsampling
    from .primitives import _bilinear_upsample
    pred = np.clip(_bilinear_upsample(values, X, Y), 0.0, 1.0)
    comp = grid * grid
    return Candidate(
        type="low_freq_field",
        params={"values": values.tolist(), "grid": grid},
        predicted=pred,
        complexity=comp,
    )


def fit_gaussian_blob(
    target: np.ndarray, X: np.ndarray, Y: np.ndarray, mask: np.ndarray,
    *, residual: Optional[np.ndarray] = None,
) -> Optional[Candidate]:
    """Fit a single anisotropic Gaussian blob.

    When ``residual`` is provided (typically ``target - base_prediction``),
    the peak is chosen at the largest-magnitude residual pixel and σx/σy
    come from second moments of the residual magnitude. Otherwise the
    peak is the largest deviation from the masked mean.

    The returned candidate's ``predicted`` field is the *composited*
    prediction over ``residual``: ``base + blob_color`` weighted by alpha
    when ``residual`` is given, else a flat color (only useful for
    inspection — the encoder uses this fitter only as a residual layer).
    """
    if mask.sum() < 64:
        return None
    if residual is None:
        mean = target[mask].mean(axis=0)
        residual = target - mean
        base_pred = np.broadcast_to(mean, target.shape).copy()
    else:
        base_pred = target - residual

    mag = np.linalg.norm(residual, axis=-1)
    mag = np.where(mask, mag, 0.0)
    if mag.max() < 1e-3:
        return None
    idx = np.unravel_index(np.argmax(mag), mag.shape)
    cx, cy = float(X[idx]), float(Y[idx])
    peak_color = np.clip(target[idx], 0.0, 1.0)

    # 2nd-moment estimate for anisotropic sigmas (no rotation in Phase 2).
    # Restrict to pixels near the peak to avoid being biased by background
    # residual noise spread across the whole frame.
    peak_mag = mag.max()
    weight = np.where(mag >= 0.5 * peak_mag, mag, 0.0)
    total = float(weight.sum())
    if total <= 0:
        return None
    mx = float((weight * (X - cx) ** 2).sum() / total)
    my = float((weight * (Y - cy) ** 2).sum() / total)
    sigma_x = float(np.clip(np.sqrt(max(mx, 1e-6)), 0.03, 1.0))
    sigma_y = float(np.clip(np.sqrt(max(my, 1e-6)), 0.03, 1.0))

    dx = (X - cx) / sigma_x
    dy = (Y - cy) / sigma_y
    alpha = np.exp(-0.5 * (dx * dx + dy * dy))
    composed = base_pred * (1.0 - alpha[..., None]) + peak_color * alpha[..., None]
    composed = np.clip(composed, 0.0, 1.0)

    return Candidate(
        type="gaussian_blob",
        params={
            "center": [cx, cy],
            "sigma_x": sigma_x,
            "sigma_y": sigma_y,
            "color": peak_color.tolist(),
        },
        predicted=composed,
        complexity=BASE_COMPLEXITY["gaussian_blob"],
    )


# ---------------------------------------------------------------------------
# encoder driver


PRIMARY_FITTERS: Tuple[Callable[..., Optional[Candidate]], ...] = (
    fit_constant_color,
    fit_linear_gradient,
    fit_radial_gradient,
    fit_checkerboard,
    fit_square_wave,
    fit_dot_grid,
    fit_axis_threshold_constants,
    fit_line_threshold_constants,
)


def _commit_constant_child(memory: Memory, rgb_list) -> str:
    n = memory.new_node(
        "constant_color",
        params={"rgb": list(rgb_list)},
        complexity=BASE_COMPLEXITY["constant_color"],
    )
    return n.id


def _commit_candidate(memory: Memory, cand: Candidate, fit_mse: float) -> str:
    """Add a candidate to the memory and return its node id.

    Threshold candidates (axis_threshold / line_threshold) are stored
    with two ConstantColor children; the helper params ``_pos_rgb`` and
    ``_neg_rgb`` carry the colors temporarily.
    """
    if cand.type in ("axis_threshold", "line_threshold"):
        params = dict(cand.params)
        pos_rgb = params.pop("_pos_rgb")
        neg_rgb = params.pop("_neg_rgb")
        pos_id = _commit_constant_child(memory, pos_rgb)
        neg_id = _commit_constant_child(memory, neg_rgb)
        n = memory.new_node(
            cand.type, params=params, children=[pos_id, neg_id],
            complexity=cand.complexity,
            fit={"mse": fit_mse},
        )
        return n.id
    n = memory.new_node(
        cand.type, params=dict(cand.params),
        complexity=cand.complexity, fit={"mse": fit_mse},
    )
    return n.id


def _encode_region(
    memory: Memory,
    target: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    mask: np.ndarray,
    depth: int,
    max_depth: int,
    lam: float,
    *,
    max_residual_layers: int = 1,
) -> Tuple[str, float, int]:
    """Encode the masked region of ``target`` and return (node_id, mse, complexity).

    Strategy:

    1. Run all primary monolithic fitters (each is fast).
    2. Pick the lowest-scoring candidate.
    3. If the winner is a threshold (axis or line) and we still have
       depth budget, try a single refinement pass that re-encodes each
       half-region. We accept the refinement only if the combined score
       beats the un-refined threshold by a margin. This adds O(2 * R)
       recursive calls per accepted split (where R is the recursion
       budget) instead of O(splits * 2^depth).
    4. Otherwise (winner is non-threshold), if ``max_residual_layers > 0``,
       try wrapping the winner in a ``composition`` with one residual
       Gaussian-blob correction layer. Adopt only if the composited score
       beats the un-wrapped score by ≥5%.
    """

    candidates: List[Tuple[Candidate, float, float]] = []
    for fit in PRIMARY_FITTERS:
        cand = fit(target, X, Y, mask)
        if cand is None:
            continue
        m = _masked_mse(target, cand.predicted, mask)
        candidates.append((cand, m, _score(m, cand.complexity, lam)))

    fallback = fit_low_freq_field(target, X, Y, mask, grid=8)
    fmse = _masked_mse(target, fallback.predicted, mask)
    candidates.append((fallback, fmse, _score(fmse, fallback.complexity, lam)))

    candidates.sort(key=lambda kv: kv[2])
    best_cand, best_mse, best_score = candidates[0]

    # If we have depth budget, try refining the best *threshold* candidate
    # (whether or not it is the global winner). Threshold splits with
    # constant children often lose to a low-freq fallback, but a refined
    # split with structured children can beat both.
    if depth < max_depth and mask.sum() > 200:
        thr_candidates = [c for c in candidates
                          if c[0].type in ("axis_threshold", "line_threshold")]
        if thr_candidates:
            thr_cand, thr_mse, thr_score = thr_candidates[0]
            refined = _try_refine_threshold(
                memory, target, X, Y, mask, thr_cand, thr_mse, thr_score,
                depth, max_depth, lam, baseline_score=best_score,
                max_residual_layers=max_residual_layers,
            )
            if refined is not None:
                return refined

    # Residual layering: only on non-threshold winners. Thresholds are
    # already structured; piling a blob on top of them tends to overfit.
    if (max_residual_layers > 0
            and best_cand.type not in ("axis_threshold", "line_threshold")):
        residual = _try_residual_layer(
            memory, target, X, Y, mask, best_cand, best_mse, best_score, lam,
        )
        if residual is not None:
            return residual

    node_id = _commit_candidate(memory, best_cand, best_mse)
    return node_id, best_mse, best_cand.complexity


def _try_residual_layer(
    memory: Memory,
    target: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    mask: np.ndarray,
    base_cand: Candidate,
    base_mse: float,
    base_score: float,
    lam: float,
) -> Optional[Tuple[str, float, int]]:
    """Try wrapping ``base_cand`` in a ``composition`` with one residual blob.

    Returns ``(node_id, mse, complexity)`` of the committed composition,
    or ``None`` if no correction beat the base by ≥5%.
    """
    residual = target - base_cand.predicted
    blob = fit_gaussian_blob(target, X, Y, mask, residual=residual)
    if blob is None:
        return None

    composed_mse = _masked_mse(target, blob.predicted, mask)
    composed_complexity = (
        BASE_COMPLEXITY["composition"] + base_cand.complexity + blob.complexity
    )
    composed_score = _score(composed_mse, composed_complexity, lam)
    if composed_score >= base_score * 0.95:
        return None

    base_id = _commit_candidate(memory, base_cand, base_mse)
    blob_node = memory.new_node(
        "gaussian_blob",
        params=dict(blob.params),
        complexity=blob.complexity,
        fit={"mse": composed_mse},
    )
    comp_node = memory.new_node(
        "composition",
        params={},
        children=[base_id, blob_node.id],
        complexity=BASE_COMPLEXITY["composition"],
        fit={"mse": composed_mse},
    )
    return comp_node.id, composed_mse, composed_complexity


def _try_refine_threshold(
    memory, target, X, Y, mask, cand, base_mse, base_score, depth, max_depth, lam,
    *, baseline_score: float, max_residual_layers: int = 1,
):
    """Replace a threshold candidate's two constant children with recursively
    encoded sub-trees. Adopt only if the refined combined score beats both
    the un-refined threshold and the current global best by a margin."""

    if cand.type == "axis_threshold":
        coord = X if cand.params["axis"] == "x" else Y
        pos_mask = (coord >= cand.params["t"]) & mask
    else:  # line_threshold
        nx, ny, c = cand.params["nx"], cand.params["ny"], cand.params["c"]
        pos_mask = ((nx * X + ny * Y) >= c) & mask
    neg_mask = mask & ~pos_mask
    if pos_mask.sum() < 64 or neg_mask.sum() < 64:
        return None

    scratch_pos = Memory(root_id="tmp", nodes={})
    scratch_neg = Memory(root_id="tmp", nodes={})
    pos_id, pos_mse, pos_c = _encode_region(
        scratch_pos, target, X, Y, pos_mask, depth + 1, max_depth, lam,
        max_residual_layers=max_residual_layers,
    )
    neg_id, neg_mse, neg_c = _encode_region(
        scratch_neg, target, X, Y, neg_mask, depth + 1, max_depth, lam,
        max_residual_layers=max_residual_layers,
    )
    pos_pred = _render_subtree(scratch_pos, pos_id, X, Y)
    neg_pred = _render_subtree(scratch_neg, neg_id, X, Y)
    combined = np.where(pos_mask[..., None], pos_pred, neg_pred)
    m = _masked_mse(target, combined, mask)
    comp = BASE_COMPLEXITY[cand.type] + pos_c + neg_c
    s = _score(m, comp, lam)
    # Require a meaningful improvement over the global baseline (not just
    # over the un-refined threshold) so we don't add complexity for nothing.
    threshold_score = min(base_score, baseline_score) * 0.95
    if s >= threshold_score:
        return None

    pos_committed = _import_subtree(memory, scratch_pos, pos_id)
    neg_committed = _import_subtree(memory, scratch_neg, neg_id)
    params = {k: v for k, v in cand.params.items() if not k.startswith("_")}
    node = memory.new_node(
        cand.type,
        params=params,
        children=[pos_committed, neg_committed],
        complexity=BASE_COMPLEXITY[cand.type],
        fit={"mse": m},
    )
    return node.id, m, BASE_COMPLEXITY[cand.type] + pos_c + neg_c


def _render_subtree(memory: Memory, root_id: str, X, Y) -> np.ndarray:
    from .render import render_node
    rgb, _ = render_node(memory, root_id, X, Y)
    return rgb


def _import_subtree(dst: Memory, src: Memory, root_id: str) -> str:
    """Copy nodes reachable from ``root_id`` in ``src`` into ``dst`` with fresh ids."""
    id_map: Dict[str, str] = {}

    def walk(nid: str) -> str:
        if nid in id_map:
            return id_map[nid]
        node = src.nodes[nid]
        new_node_id = new_id()
        id_map[nid] = new_node_id
        new_children = [walk(c) for c in node.children]
        new_node = Node(
            id=new_node_id,
            type=node.type,
            params=dict(node.params),
            children=new_children,
            frame_transform=node.frame_transform,
            interpretations=list(node.interpretations),
            evidence=list(node.evidence),
            complexity=node.complexity,
            fit=dict(node.fit),
        )
        dst.add(new_node)
        return new_node_id

    return walk(root_id)


# ---------------------------------------------------------------------------
# share pass: collapse repeated sub-DAGs
#
# After the recursive top-down encoder finishes, we look for groups of
# nodes whose canonical subtrees (placement-free, see :mod:`agvm.canonical`)
# are equivalent, and merge them into a single representative under a thin
# ``composition`` wrapper that carries each occurrence's
# :class:`FrameTransform`. This turns the memory from a tree into a true
# shared-node DAG. The pass is a no-op when no repeats are found.
#
# Acceptance gate: the same MDL rule used elsewhere — share only when
# ``Δcomplexity * lam > Δmse`` (i.e. saved description length more than
# pays for any rendering drift). For the canonicalizations we currently
# implement (centered ``gaussian_blob`` / ``radial_gradient``) the render
# is bit-equivalent under the wrapper, so the MDL gate is never a
# rejection in practice — but the comparison is run every time so future
# canonicalizations stay honest.


def _share_pass(memory: Memory,
                target_full: np.ndarray,
                lam: float = 1e-4,
                max_subtree_size: int = 8) -> Dict[str, int]:
    """Merge repeated sub-DAGs in ``memory`` in-place. Returns a small
    summary dict (``{"groups", "merges", "complexity_saved"}``)."""
    from .canonical import (
        canonicalize_params,
        subtree_complexity,
        subtree_hash,
        subtree_size,
    )

    H, W = target_full.shape[:2]
    Xf, Yf = build_grid(W, H)
    before_pred = _render_subtree(memory, memory.root_id, Xf, Yf)
    before_mse = float(np.mean((target_full - before_pred) ** 2))
    before_complexity = memory.total_complexity()

    parents = memory.parent_index()

    # Group candidate nodes by (subtree_hash, type). We exclude:
    #   - the root (has no parent to rewire),
    #   - structural wrapper nodes whose children would be lost on merge
    #     (composition with multiple children we leave alone — they are
    #     usually single-occurrence root-level structures),
    #   - subtrees larger than ``max_subtree_size`` (cost cap).
    candidates: Dict[Tuple[str, str], List[str]] = {}
    for nid, node in memory.nodes.items():
        if nid == memory.root_id:
            continue
        if node.type == "interpretation":
            continue
        if not parents.get(nid):
            continue
        if subtree_size(memory, nid) > max_subtree_size:
            continue
        h = subtree_hash(memory, nid)
        candidates.setdefault((node.type, h), []).append(nid)

    summary = {"groups": 0, "merges": 0, "complexity_saved": 0}

    # Process longest groups first; smaller groups become irrelevant after
    # their members are already part of a merged subtree above.
    for key, members in sorted(
        candidates.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    ):
        # Re-check membership — earlier merges may have removed ids.
        members = [m for m in members if m in memory.nodes]
        if len(members) < 2:
            continue
        type_, _h = key
        # Verify pairwise equivalence on canonical-form params (bucketing
        # check; protects us from hash collisions).
        canon = []
        for m in members:
            cp, ft = canonicalize_params(type_, memory.nodes[m].params)
            canon.append((cp, ft, m))
        ref_cp = canon[0][0]
        equivalent = [canon[0]]
        for cp, ft, m in canon[1:]:
            if _params_equal(cp, ref_cp):
                equivalent.append((cp, ft, m))
        if len(equivalent) < 2:
            continue

        # Snapshot for revert if MDL rejects.
        snapshot = copy.deepcopy(memory.to_dict())

        # Pick a representative: prefer one whose canonical_transform is
        # identity (params already canonical), else the first.
        representative = None
        for cp, ft, m in equivalent:
            if ft is None:
                representative = (cp, ft, m)
                break
        if representative is None:
            representative = equivalent[0]
        rep_cp, rep_ft, rep_id = representative

        # Strip placement off the representative.
        memory.nodes[rep_id].params = dict(rep_cp)

        # Capture every (parent, slot, original_member, ft) edge to rewire.
        rewires: List[Tuple[str, int, Optional[Dict[str, Any]]]] = []
        for cp, ft, m in equivalent:
            for pid in parents.get(m, []):
                pnode = memory.nodes.get(pid)
                if pnode is None:
                    continue
                for slot, cid in enumerate(pnode.children):
                    if cid == m:
                        rewires.append((pid, slot, ft))

        # Rewire each parent through a thin composition wrapper carrying
        # the canonical placement transform.
        for pid, slot, ft_dict in rewires:
            parent_node = memory.nodes[pid]
            old_child_id = parent_node.children[slot]
            if old_child_id == rep_id and ft_dict is None:
                continue
            wrapper = memory.new_node(
                "composition",
                params={},
                children=[rep_id],
                frame_transform=ft_dict,
                complexity=BASE_COMPLEXITY["composition"],
            )
            parent_node.children[slot] = wrapper.id

        # Garbage-collect everything no longer reachable from root.
        live = _reachable(memory, memory.root_id)
        for nid in list(memory.nodes.keys()):
            if nid not in live:
                del memory.nodes[nid]

        # MDL acceptance check.
        after_pred = _render_subtree(memory, memory.root_id, Xf, Yf)
        after_mse = float(np.mean((target_full - after_pred) ** 2))
        after_complexity = memory.total_complexity()
        delta_mse = after_mse - before_mse
        delta_complexity = before_complexity - after_complexity
        if delta_mse > delta_complexity * lam + 1e-12:
            # Reject: restore the pre-merge snapshot.
            restored = Memory.from_dict(snapshot)
            memory.nodes = restored.nodes
            memory.root_id = restored.root_id
            memory.metrics = restored.metrics
            memory.history = restored.history
            parents = memory.parent_index()
            continue
        summary["groups"] += 1
        summary["merges"] += len(equivalent) - 1
        summary["complexity_saved"] += int(delta_complexity)
        before_mse = after_mse
        before_complexity = after_complexity
        parents = memory.parent_index()

    return summary


def _params_equal(a: Dict[str, Any], b: Dict[str, Any], eps: float = 1e-3) -> bool:
    """Structural equality on params, with float tolerance for scalars."""
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        if not _value_equal(a[k], b[k], eps):
            return False
    return True


def _value_equal(a: Any, b: Any, eps: float) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= eps
        except (TypeError, ValueError):
            return False
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_value_equal(x, y, eps) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return _params_equal(a, b, eps)
    return a == b


def _reachable(memory: Memory, root_id: str) -> set:
    seen: set = set()
    stack = [root_id]
    while stack:
        nid = stack.pop()
        if nid in seen or nid not in memory.nodes:
            continue
        seen.add(nid)
        node = memory.nodes[nid]
        for nxt in (*node.children, *node.interpretations, *node.evidence):
            stack.append(nxt)
    return seen


# ---------------------------------------------------------------------------
# public API


def encode_image(
    image: "str | np.ndarray",
    *,
    max_depth: int = 2,
    lam: float = 1e-4,
    fit_max_dim: int = 96,
    max_residual_layers: int = 1,
    share: bool = True,
) -> Memory:
    """Encode an image (path or RGB array) into a :class:`Memory`.

    The output ``Memory.metrics`` includes ``mse``, ``psnr``, source
    dimensions, and total complexity. The image dimensions are kept in
    metrics for diagnostics but are NOT used as geometry — every saved
    parameter is in centered relative coordinates.
    """
    if isinstance(image, str):
        path = image
        rgb_u8 = load_image_rgb(path)
        source = os.path.basename(path)
    else:
        rgb_u8 = np.asarray(image)
        source = None
    target_full = _to_float(rgb_u8)
    H, W = target_full.shape[:2]

    # Fit on a downsampled working grid for speed; saved geometry is
    # relative-frame so the resulting memory is independent of pixel size.
    scale = max(W, H) / float(fit_max_dim)
    if scale > 1.0:
        fw = max(8, int(round(W / scale)))
        fh = max(8, int(round(H / scale)))
        from PIL import Image as _PILImage
        fit_pil = _PILImage.fromarray(rgb_u8).resize((fw, fh), _PILImage.BILINEAR)
        target = _to_float(np.asarray(fit_pil))
    else:
        target = target_full
    fh, fw = target.shape[:2]
    X, Y = build_grid(fw, fh)
    mask = np.ones((fh, fw), dtype=bool)

    memory = Memory(root_id="", nodes={})
    root_id, mse, comp = _encode_region(
        memory, target, X, Y, mask, depth=0, max_depth=max_depth, lam=lam,
        max_residual_layers=max_residual_layers,
    )
    memory.root_id = root_id

    # Phase 3: opportunistic sharing of repeated sub-DAGs.
    share_summary: Optional[Dict[str, int]] = None
    if share:
        share_summary = _share_pass(memory, target_full, lam=lam)

    # final reconstruction for metrics, evaluated at the original size.
    Xf, Yf = build_grid(W, H)
    pred = _render_subtree(memory, root_id, Xf, Yf)
    err = float(np.mean((target_full - pred) ** 2))
    psnr = float("inf") if err <= 0 else float(10.0 * np.log10(1.0 / err))
    parents = memory.parent_index()
    shared_nodes = sum(1 for ps in parents.values() if len(ps) >= 2)
    memory.metrics = {
        "mse": err,
        "psnr": psnr,
        "complexity_total": memory.total_complexity(),
        "node_count": len(memory.nodes),
        "shared_nodes": shared_nodes,
        "source_size": [W, H],
    }
    if share_summary is not None:
        memory.metrics["share"] = share_summary
    if source:
        memory.metrics["source"] = source
    memory.log("encode", source=source, mse=err, complexity=memory.total_complexity())
    return memory


# ---------------------------------------------------------------------------
# Phase 4: RGB-D encoder.

def _load_depth(depth: "str | np.ndarray") -> np.ndarray:
    """Load a depth map from a path or ndarray and normalize to [-1, 1].

    Accepts grayscale PNGs (uint8 or uint16); 8-bit values are mapped
    such that 0 (black) -> z=-1 (far) and 255 (white) -> z=+1 (near).
    """
    if isinstance(depth, str):
        from PIL import Image as _PILImage
        img = _PILImage.open(depth)
        if img.mode == "I;16":
            arr = np.asarray(img, dtype=np.uint16).astype(np.float64) / 65535.0
        else:
            arr = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
        return arr * 2.0 - 1.0
    arr = np.asarray(depth, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype.kind == "u" or arr.max() > 1.5:
        arr = arr / 255.0
    if arr.min() >= 0.0 and arr.max() <= 1.0:
        return arr * 2.0 - 1.0
    return np.clip(arr, -1.0, 1.0)


def _kmeans_1d(values: np.ndarray, k: int, *, iters: int = 32) -> np.ndarray:
    """Tiny 1D k-means; returns an integer label array of the same shape
    as ``values``. Initial centroids are spread evenly across the
    data range so a heavily skewed input (e.g. a depth map dominated by
    background pixels) still produces ``k`` distinct clusters.
    Deterministic given the same input."""
    flat = values.ravel()
    n = flat.size
    if k <= 1 or n == 0:
        return np.zeros(values.shape, dtype=np.int64)
    lo, hi = float(flat.min()), float(flat.max())
    if hi <= lo:
        return np.zeros(values.shape, dtype=np.int64)
    # Even spacing across [lo, hi] avoids the quantile-collapse failure
    # mode where >50% of pixels share one value.
    centroids = np.linspace(lo, hi, k)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = np.abs(flat[:, None] - centroids[None, :])
        new_labels = np.argmin(d, axis=1).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):
            mask_i = labels == i
            if mask_i.any():
                centroids[i] = flat[mask_i].mean()
    return labels.reshape(values.shape)


def encode_rgbd(
    rgb: "str | np.ndarray",
    depth: "str | np.ndarray",
    *,
    k: int = 3,
    lam: float = 1e-4,
) -> Memory:
    """Phase 4: encode a paired RGB image + depth map into a 3D memory.

    Pixels are clustered by depth into ``k`` groups (1D k-means). Each
    cluster becomes a single ``gaussian_blob_3d`` whose params are
    derived analytically from the cluster's spatial moments (centroid
    xy, std-dev for sigmas), mean depth (z), and mean color. The result
    is a :class:`Memory` with ``dims=3`` and a single root
    ``composition`` whose children are the per-cluster blobs.

    The encoder is intentionally simple — it demonstrates that the
    schema, renderer, and CLI handle 3D inputs end-to-end. Richer
    primitives (slabs, true 3D fields) are out of scope for Phase 4.
    """
    # -- Load inputs ----------------------------------------------------
    if isinstance(rgb, str):
        rgb_u8 = load_image_rgb(rgb)
        source = os.path.basename(rgb)
    else:
        rgb_u8 = np.asarray(rgb)
        source = None
    rgb_f = _to_float(rgb_u8)
    H, W = rgb_f.shape[:2]
    z_map = _load_depth(depth)
    if z_map.shape != (H, W):
        from PIL import Image as _PILImage
        z_pil = _PILImage.fromarray(
            ((z_map * 0.5 + 0.5).clip(0, 1) * 255.0 + 0.5).astype(np.uint8)
        ).resize((W, H), _PILImage.BILINEAR)
        z_map = (np.asarray(z_pil, dtype=np.float64) / 255.0) * 2.0 - 1.0

    # -- Cluster by depth ----------------------------------------------
    labels = _kmeans_1d(z_map, k)
    X, Y = build_grid(W, H)

    memory = Memory(root_id="", nodes={}, dims=3)
    root = Node(id=new_id(), type="composition", complexity=BASE_COMPLEXITY["composition"])
    memory.add(root)
    memory.root_id = root.id

    # Per-cluster blobs, ordered far -> near so that to_dict and
    # rendering are both deterministic.
    cluster_ids = sorted(np.unique(labels))
    by_z: List[Tuple[float, str]] = []
    for cid in cluster_ids:
        m = labels == cid
        if not m.any():
            continue
        xs = X[m]
        ys = Y[m]
        zs = z_map[m]
        cx = float(xs.mean())
        cy = float(ys.mean())
        cz = float(zs.mean())
        # Spatial spread: clamp to a sensible range so a tight cluster
        # still fades smoothly into its neighbours.
        sx = float(max(xs.std(), 0.05))
        sy = float(max(ys.std(), 0.05))
        sz = float(max(zs.std(), 0.02))
        cluster_color = rgb_f[m].mean(axis=0)
        node = Node(
            id=new_id(),
            type="gaussian_blob_3d",
            params={
                "center": [cx, cy, cz],
                "sigma_x": sx,
                "sigma_y": sy,
                "sigma_z": sz,
                "color": cluster_color.tolist(),
            },
            complexity=BASE_COMPLEXITY["gaussian_blob_3d"],
        )
        memory.add(node)
        by_z.append((cz, node.id))

    by_z.sort(key=lambda t: t[0])  # far -> near
    root.children = [nid for _, nid in by_z]

    # -- Metrics --------------------------------------------------------
    from .render import render_rgbd  # local import to avoid cycle
    rendered_rgb, rendered_z = render_rgbd(memory, size=(W, H))
    pred = rendered_rgb.astype(np.float64) / 255.0
    err = float(np.mean((rgb_f - pred) ** 2))
    psnr = float("inf") if err <= 0 else float(10.0 * np.log10(1.0 / err))
    z_valid = ~np.isnan(rendered_z)
    z_mse = (
        float(np.mean((z_map[z_valid] - rendered_z[z_valid]) ** 2))
        if z_valid.any() else float("nan")
    )
    memory.metrics = {
        "mse": err,
        "psnr": psnr,
        "complexity_total": memory.total_complexity(),
        "node_count": len(memory.nodes),
        "shared_nodes": 0,
        "source_size": [W, H],
        "depth_mse": z_mse,
        "k_clusters": int(len(by_z)),
    }
    if source:
        memory.metrics["source"] = source
    memory.log("encode_rgbd", source=source, mse=err, depth_mse=z_mse,
               k=int(len(by_z)),
               complexity=memory.total_complexity())
    return memory
