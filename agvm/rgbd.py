"""RGB-D encoder: a small stack of flat layers at different depths.

Experimental. Pixels are grouped by depth; the farthest group becomes a
backdrop plane and every other group becomes one ellipse, rectangle or soft
blob at the group's mean depth, whichever matches its silhouette best. It
suits simple scenes made of a few separate objects, not real depth captures.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from .frame import build_grid
from .images import load_image_rgb
from .memory import Memory
from .primitives import BASE_COMPLEXITY
from .render import render_rgbd
from .shapes import coverage, make_params, pixel_steps


def load_depth(depth: "Union[str, np.ndarray]") -> np.ndarray:
    """Load a depth map as ``[-1, 1]`` floats; larger means nearer.

    Integer images span their dtype's range (0 is farthest). Float arrays
    are used as they are and must already lie in ``[-1, 1]``.
    """
    if not isinstance(depth, np.ndarray):
        from PIL import Image
        with Image.open(depth) as img:
            if img.mode.startswith("I"):
                arr = np.asarray(img).astype(np.int64)
                return np.clip(arr / 65535.0, 0, 1) * 2.0 - 1.0
            depth = np.asarray(img.convert("L"))
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"expected a 2D depth map, got shape {depth.shape}")
    if depth.dtype.kind in "ui":
        return depth.astype(np.float64) / np.iinfo(depth.dtype).max * 2.0 - 1.0
    z = depth.astype(np.float64)
    if not np.isfinite(z).all() or z.min() < -1 - 1e-6 or z.max() > 1 + 1e-6:
        raise ValueError("float depth maps must contain finite values in [-1, 1]")
    return np.clip(z, -1.0, 1.0)


def _kmeans_1d(values: np.ndarray, k: int, iters: int = 32) -> np.ndarray:
    """Deterministic 1D k-means; returns labels shaped like ``values``."""
    flat = values.ravel()
    lo, hi = float(flat.min()), float(flat.max())
    if k <= 1 or hi <= lo:
        return np.zeros(values.shape, dtype=np.int64)
    centers = np.linspace(lo, hi, k)
    labels = None
    for _ in range(iters):
        new = np.abs(flat[:, None] - centers[None, :]).argmin(axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for i in range(k):
            if (labels == i).any():
                centers[i] = flat[labels == i].mean()
    return labels.reshape(values.shape)


def encode_rgbd(rgb, depth, *, k: int = 3, lam: float = 1e-4) -> Memory:
    """Encode an RGB image plus depth map into a ``dims=3`` memory with at
    most ``k`` depth layers (one backdrop and up to ``k - 1`` shapes)."""
    import os

    if k < 1:
        raise ValueError("k must be >= 1")
    source: Optional[str] = (os.path.basename(os.fspath(rgb))
                             if isinstance(rgb, (str, os.PathLike)) else None)
    img = load_image_rgb(rgb).astype(np.float64) / 255.0
    H, W = img.shape[:2]
    z = load_depth(depth)
    if z.shape != (H, W):
        # Nearest neighbour: averaging depths across an edge invents surfaces.
        z = z[(np.arange(H) * z.shape[0] // H)[:, None], np.arange(W) * z.shape[1] // W]
    labels = _kmeans_1d(z, k)
    X, Y = build_grid(W, H)
    steps = pixel_steps(X, Y)

    memory = Memory(root_id="", nodes={}, dims=3)
    groups = sorted((float(z[labels == i].mean()), int(i)) for i in np.unique(labels))
    kids = []
    for order, (cz, i) in enumerate(groups):
        m = labels == i
        color = img[m].mean(axis=0)
        place = {"translate": [0.0, 0.0], "scale": [1.0, 1.0], "rotate": 0.0,
                 "translate_z": round(cz, 4)}
        if order == 0:
            node = memory.new_node("constant_color", params={"rgb": np.round(color, 4).tolist()},
                                   frame_transform=place,
                                   complexity=BASE_COMPLEXITY["constant_color"])
            kids.append(node.id)
            continue
        cx, cy = float(X[m].mean()), float(Y[m].mean())
        cov = np.cov(np.stack([X[m], Y[m]])) + 1e-6 * np.eye(2) if m.sum() > 2 else 1e-4 * np.eye(2)
        var, vec = np.linalg.eigh(cov)
        theta = float(np.arctan2(vec[1, 0], vec[0, 0]))
        s = np.sqrt(var)
        best = None
        # A filled ellipse has std = r/2 per axis; a filled rectangle r/sqrt(3).
        for kind, factor in (("ellipse", 2.0), ("rectangle", 3 ** 0.5), ("gaussian_blob_3d", 1.0)):
            blob = kind == "gaussian_blob_3d"
            geo = np.array([cx, cy, *(np.maximum(s * factor, 1e-3)), 0.0 if blob else theta])
            if blob:
                geo[2:4] = np.maximum(np.sqrt(np.diag(cov)), 1e-3)
            c = coverage("gaussian_blob" if blob else kind, geo, X, Y, steps)
            miss = float(((c - m) ** 2).mean())
            if best is None or miss < best[0]:
                best = (miss, kind, geo)
        _, kind, geo = best
        if kind == "gaussian_blob_3d":
            params = {"center": [round(cx, 4), round(cy, 4), round(cz, 4)],
                      "sigma_x": round(float(geo[2]), 4), "sigma_y": round(float(geo[3]), 4),
                      "sigma_z": round(float(max(z[m].std(), 0.02)), 4),
                      "color": np.round(color, 4).tolist()}
            place = None
        else:
            params = make_params(kind, geo, color, 1.0)
        kids.append(memory.new_node(kind, params=params, frame_transform=place,
                                    complexity=BASE_COMPLEXITY[kind]).id)
    memory.root_id = memory.new_node("composition", children=kids,
                                     complexity=BASE_COMPLEXITY["composition"]).id

    out, out_z = render_rgbd(memory, size=(W, H))
    err = float(np.mean((img - out / 255.0) ** 2))
    seen = ~np.isnan(out_z)
    z_err = float(np.mean((z[seen] - out_z[seen]) ** 2)) if seen.any() else None
    memory.metrics = {
        "mse": err, "psnr": float("inf") if err <= 0 else float(-10.0 * np.log10(err)),
        "complexity_total": memory.total_complexity(), "node_count": len(memory.nodes),
        "shared_nodes": 0, "source_size": [W, H], "depth_mse": z_err, "k_clusters": len(kids),
    }
    if source:
        memory.metrics["source"] = source
    memory.log("encode_rgbd", source=source, mse=err, depth_mse=z_err, k=len(kids),
               complexity=memory.total_complexity())
    return memory
