# Adaptive Generative Visual Memory

## Install

Free and open source (MIT). Runs locally with only NumPy and Pillow — no API keys, no network, no pretrained models.

```bash
# Recommended: install the CLI in its own environment
uv tool install https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/releases/download/v0.1.0/agvm-0.1.0-py3-none-any.whl
# or
pipx install https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/releases/download/v0.1.0/agvm-0.1.0-py3-none-any.whl

agvm encode my-image.png          # writes a small JSON memory
agvm render memories/my-image.json --size 512x512
```

Status (2026-12-14): research prototype, version 0.1.0. All 70 tests pass on Python 3.10+.
Project continuation notes live in [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md).

A research prototype that stores still images **as small generative
programs** rather than as pixels. Each image is encoded into a tree of
parametric primitives (gradients, thresholds, periodic fields, blobs,
…) expressed entirely in **relative, center-origin coordinates**. The
saved memory is a tiny JSON file that can be re-rendered at any
resolution, simplified by ordered "decay", or annotated with
higher-level concept interpretations *without altering the underlying
perceptual evidence*.

This repository ships **Phases 1–4**: a no-API, no-pretrained-model
implementation that produces inspectable memories from a hand-built
library of primitives, with residual-correction layers (Phase 2),
reusable shared sub-structures (Phase 3), and **opt-in 3D / depth-
bearing memories** (Phase 4).

---

## Why generative memory

Human visual memory does not preserve pixels — it preserves a
description that can be re-rendered, simplified, and re-interpreted as
context changes. Storing an image as a program rather than a raster
gives several useful properties for free:

- **Resolution independence.** Saved geometry is in `[-1, 1]` units,
  not pixels. The same memory renders at 64×64 or 4096×4096.
- **Inspectable structure.** A memory is a small JSON tree describing
  *what* the encoder thinks the image is.
- **Graceful degradation.** "Decay" applies an ordered sequence of
  simplifications (drop low-frequency residuals, quantize palette,
  coarsen periodic patterns, collapse near-uniform thresholds, finally
  collapse to a single mean color) that strictly does not increase
  complexity and is reversible only in the sense that the original is
  preserved on disk.
- **Concept overlay without mutation.** A higher-level reusable
  concept ("tree-like", "horizon split") can be attached as an
  *interpretation* node that points at evidence by id. The evidence
  nodes themselves are never edited.

This is intentionally *not* a neural method. Phase 1 is a hand-curated
primitive library plus a fast analytical fitter and a small MDL-style
score `mse + λ·complexity`. The goal is a transparent, testable
foundation; later phases can swap in learned primitives or richer
search.

---

## Installing & running

```bash
# from the repo root
pip install -e .
python -m agvm validate          # encode every sample, print metrics
python -m agvm encode sample_images/01_horizontal_split_blue_green.png
python -m agvm render memories/01_horizontal_split_blue_green.json --size 256x256
```

`agvm` is also installed as a console script.

Dependencies: `numpy>=1.24`, `Pillow>=9.5`. Tests need `pytest`.

```bash
python -m pytest -q
```

---

## Coordinate convention

```
        x = -1                     x = +1
   y = -1  +-----------------------+
           |                       |
           |          ●  (0, 0)    |   y INCREASES DOWNWARD
           |                       |
   y = +1  +-----------------------+
```

- The **center of the frame is the origin**.
- `x ∈ [-1, 1]` left → right.
- `y ∈ [-1, 1]` top → bottom (matches array row order, no flips).
- All saved geometry is in these units. Memories never contain pixel
  widths/heights. (This is enforced by `recall.validate()` and tested.)

A node may also carry a `frame_transform` (per-axis translate + scale,
rotation reserved) that places its local frame into its parent's
frame. This makes nested local structures (e.g. a reusable shape used
at two scene locations) compose cleanly. The encoder in Phase 1 emits
identity transforms only; the renderer fully supports them.

---

## Memory schema (v2)

A memory is a JSON object. Phase 4 introduced `dims` and a 3D
`frame.convention`. v1 files are still loaded transparently and
upgraded to v2 with `dims=2` on save.

```jsonc
{
  "schema_version": 2,
  "dims": 2,                                  // or 3 for centered unit cube
  "frame": { "convention": "centered_unit_y_down", "extent": [[-1,1], [-1,1]] },
  "root_id": "n…",
  "nodes": {
    "n…": {
      "id": "n…",
      "type": "axis_threshold",
      "params": { "axis": "y", "t": 0.05 },
      "children": ["nA", "nB"],         // primitive-specific meaning
      "frame_transform": null,           // or {translate, scale, rotate, [translate_z, scale_z]}
      "interpretations": [],             // ids of attached concept nodes
      "evidence": [],                    // (interpretation nodes) ids of source nodes
      "complexity": 2,
      "fit": { "mse": 0.0001 }
    }
  },
  "metrics": { "mse": …, "psnr": …, "complexity_total": …, "node_count": … },
  "history": [ { "op": "encode", "ts": … }, … ]
}
```

The graph is a DAG by id, not a strict tree, so `interpretation` nodes
can reference perceptual evidence without duplicating it.

### Built-in primitive types

| Type | Renders | Children meaning |
|---|---|---|
| `constant_color` | uniform RGB | — |
| `linear_gradient` | per-channel `c0 + cx·x + cy·y` | — |
| `radial_gradient` | Gaussian falloff between two colors | — |
| `axis_threshold` | picks child by `y ≥ t` or `x ≥ t` | `[below, above]` |
| `line_threshold` | picks child by `n·p ≥ c` | `[neg, pos]` |
| `checkerboard` | parity of `floor(fx·x)+floor(fy·y)` | — |
| `square_wave` | 1D stripe pattern along x or y | — |
| `dot_grid` | Gaussian dots on a lattice | — |
| `gaussian_blob` | single anisotropic blob with alpha | — |
| `gaussian_blob_3d` | as `gaussian_blob`, plus `z`/`sigma_z` for the 3D depth buffer (Phase 4) | — |
| `low_freq_field` | bilinear-upsampled small color grid (fallback) | — |
| `residual_field` | small high-frequency residual added on top | — |
| `composition` | alpha-over compositing of layers | layers, back to front |
| `interpretation` | renders nothing | non-rendering concept overlay |

---

## CLI

All commands live under `python -m agvm <subcommand>` (or just
`agvm <subcommand>`).

```text
encode   IMAGE [-o OUT.json] [--max-depth N] [--max-residuals N] [--share/--no-share]
                                               Encode an image into a memory.
render   MEMORY.json [-o OUT.png] [--size WxH] [--layers]
                                               Render a memory to PNG.
encode-rgbd RGB.png DEPTH.png [-o OUT.json] [-k N]
                                               Phase 4: encode an RGB-D pair into a dims=3 memory.
render-rgbd MEMORY.json [-o OUT.png] [--depth-output OUT.depth.png] [--size WxH]
                                               Phase 4: render a 3D memory to RGB + a depth pseudocolor PNG.
compare  IMAGE MEMORY.json [-o DIFF.png]       Print mse/psnr/ssim_lite (JSON).
decay    MEMORY.json --level {1..6} [-o OUT]   Apply ordered decay.
update   MEMORY.json --node ID --concept NAME --evidence id1,id2  Attach interpretation.
summary  MEMORY.json                           Inspect a memory (incl. concept overlays).
recall   [--dir DIR] [--with-concepts]         List saved memories.
gallery  [--samples DIR] [--memories DIR] [-o OUT.png] [--cell N]
                                               Render a contact-sheet PNG: target | recon | diff.
inspect  MEMORY.json [-o OUT.png]              Render a labeled DAG diagram of a memory.
validate [--samples DIR] [--memories DIR] [--outputs DIR]
                                               Encode every sample image and report a table.
```

Examples:

```bash
agvm encode sample_images/07_tree_like_nested_scene.png -o memories/tree.json
agvm render memories/tree.json -o outputs/tree.512.png --size 512x512
agvm compare sample_images/07_tree_like_nested_scene.png memories/tree.json -o outputs/tree.diff.png
agvm decay memories/tree.json --level 3 -o memories/tree.decay3.json
agvm update memories/tree.json --node ROOT_ID --concept tree_like --evidence n_horizon,n_canopy
agvm summary memories/tree.json
agvm gallery -o outputs/gallery.png
agvm inspect memories/tree.json -o outputs/tree.diagram.png
```

### Visual artifacts

`agvm gallery` produces a single PNG with one row per saved memory and
three columns — original, reconstruction, and a 4× exaggerated
absolute-difference panel — together with a caption strip showing each
memory's MSE, PSNR, complexity, node count, and any attached concepts.
See [outputs/gallery.png](outputs/gallery.png).

`agvm inspect` produces a labeled DAG diagram of a single memory:
solid grey arrows are rendering edges (parent → child), dashed orange
arrows are concept-overlay edges (`interpretation` → evidence), and
boxes are color-coded by primitive type with the root highlighted in
blue. See e.g. [outputs/07_tree_like_nested_scene.tree.png](outputs/07_tree_like_nested_scene.tree.png).

---

## Sample images

`sample_images/` contains 12 synthetic targets together with
[manifest.json](sample_images/manifest.json), which lists, per image,
which primitive families an *adequate* encoder should consider
(thresholds, gradients, periodic patterns, etc). The test suite uses
the manifest to assert that the encoder picks at least one expected
family per image and stays inside per-sample MSE budgets. Samples 09
(complex polygon patches) and 10 (low-frequency noise) deliberately
have a loose budget — the spec says the encoder should *not overfit*
random or out-of-vocabulary content.

Running `agvm validate` produces a table like:

```
image                                         mse     psnr   cmpx  nodes  shrd  types
01_horizontal_split_blue_green.png         0.0000    60.80      4      3     0  axis_threshold,constant_color
02_vertical_split_red_blue.png             0.0000    57.49      4      3     0  axis_threshold,constant_color
03_checkerboard_8x8.png                    0.0008    31.03      5      1     0  checkerboard
04_vertical_stripes_square_wave.png        0.0036    24.41      4      1     0  square_wave
05_linear_gradient_left_right.png          0.0000    58.82      4      1     0  linear_gradient
06_radial_gradient_glow.png                0.0003    35.57      6      1     0  radial_gradient
07_tree_like_nested_scene.png              0.0031    25.10     21      9     0  axis_threshold,constant_color,radial_gradient,square_wave
08_layered_occlusion_depth_proxy.png       0.0075    21.23     21      7     0  axis_threshold,checkerboard,constant_color,line_threshold,square_wave
09_complex_polygon_color_patches.png       0.0124    19.08     64      1     0  low_freq_field
10_low_frequency_noise_field.png           0.0029    25.33      1      1     0  constant_color
11_diagonal_threshold_split.png            0.0019    27.23     21     11     0  constant_color,line_threshold
12_periodic_dot_grid.png                   0.0221    16.55      7      1     0  dot_grid
```

The `shrd` column counts nodes referenced from more than one parent
edge — Phase 3's reusable-sub-structure mechanism. None of the 12
built-in samples contain literal repeats of an encoder-fittable
sub-structure, so the column is zero across the suite; sharing kicks
in on hand-built or repeat-heavy memories (see `tests/test_sharing.py`).

All reconstructions and side-by-side diffs land in `outputs/`.

---

## Encoder

`agvm.encoder.encode_image(path, max_depth=2, lam=1e-4, fit_max_dim=96)`:

1. Load the image and downsample to a small fitting grid (default
   96 px on the long side). Saved geometry is relative, so this
   sub-sampling does not affect the fidelity of the saved program at
   higher render sizes — only of the fit.
2. Run every primitive's analytical fitter (per-channel least squares
   for gradients, coarse-then-fractional integer/period sweep for
   periodic patterns, mass-centroid + sigma sweep for blobs, etc).
3. Score each candidate with `MSE + λ · complexity`, where
   `complexity` is a small fixed cost per primitive type (see
   `BASE_COMPLEXITY` in `agvm/primitives.py`). Pick the best.
4. If the best (or best *threshold*) candidate is an axis or line
   threshold, recursively re-encode each side once (bounded by
   `max_depth`) and adopt the refined split only if it improves the
   global score by ≥ 5 %.
5. Fall back to `low_freq_field` (an 8×8 upsampled color grid) when no
   structured fit is good enough.

The encoder is intentionally **adaptive**: it does not run a fixed
recipe. It tries every primitive and lets the MDL score arbitrate.

---

## Decay (graceful forgetting)

`agvm.decay.apply_decay(memory, level=N)` applies levels `1..N`
cumulatively to a deep copy of the memory:

| Level | Effect |
|---|---|
| 1 | replace `low_freq_field` / `residual_field` with their mean color |
| 2 | quantize all RGB params to a 4-color palette |
| 3 | halve `checkerboard` / `square_wave` frequencies; double `dot_grid` spacing |
| 4 | merge thresholds whose two children have nearly identical color |
| 5 | drop near-transparent layers from compositions |
| 6 | collapse the entire memory to a single mean-color constant |

Each level reduces (or, occasionally for level 6, replaces with) total
complexity, and the result is always renderable.

## Update (concept attachment without mutation)

`agvm.update.add_interpretation(memory, parent_id, concept,
evidence_ids)` creates a non-rendering `interpretation` node, links it
to a parent, and back-references it from each evidence node's
`interpretations` list. **The evidence nodes' `type`, `params`,
`children`, and `fit` are never modified.** This is enforced by tests.

## Recall

`agvm.recall.list_memories(dir)` returns a JSON-friendly listing of
saved memories with their source, MSE, complexity, and node count.
`summarize(memory)` returns a structured report. `validate(memory)`
returns a list of structural issues — including the rule that no node
may carry pixel-coordinate parameters.

---

## Tests

`pytest -q` (about 100 s on a laptop, dominated by encoding the 12
samples once for a session-scoped fixture):

- `test_frame.py` — grid centering, y-down, frame inverse map.
- `test_primitives.py` — each primitive renders deterministically and
  serializes losslessly.
- `test_encoding_samples.py` — manifest-driven: each sample uses a
  primitive family the manifest expects (with documented aliases) and
  meets a per-sample MSE budget.
- `test_roundtrip.py` — save → load → render is byte-identical.
- `test_reconstruction_size.py` — same memory at 64² vs 256²
  downsampled has matching layout.
- `test_decay.py` — every level renders and stays at-or-below the
  original complexity (within slack).
- `test_update.py` — interpretation nodes never mutate evidence.
- `test_recall.py`, `test_cli.py` — recall/CLI smoke.

---

## What's new in Phase 2

The encoder can now emit **residual-correction layers**: when a single
primitive leaves a localized bright/dark spot, the encoder may wrap
the base fit in a `composition` node and stack a `gaussian_blob` on
top of it. The wrapper is only accepted when the combined
`MSE + λ · complexity` improves by more than 5% over the base fit, so
samples whose primitives already explain them cleanly stay
single-node.

- `encode --max-residuals N` — cap on residual layers per region
  (default `1`; pass `0` to disable).
- `render --layers` — when the root is a `composition`, render every
  layer onto a flat background plus the cumulative composite,
  side-by-side, so the additive structure is visible at a glance.

The Phase 2 gallery snapshot lives at
[outputs/gallery.phase2.png](outputs/gallery.phase2.png).

---

## What's new in Phase 3

A memory is now a **shared-node DAG**: a single node may be referenced
by more than one parent edge, with each occurrence carrying its own
`frame_transform` via a thin `composition`-of-one **wrapper**. This
lets one canonical sub-structure (a blob, a fitted region, an entire
sub-tree) appear at multiple positions, scales, or orientations
without duplicating its parameters.

Key pieces:

- `agvm/canonical.py` — params canonicalization (e.g. extract a
  `gaussian_blob`'s center into a `FrameTransform`, leaving the
  canonical params with `center=[0,0]`) and Merkle-style `subtree_hash`.
- `encode --share / --no-share` (default on) — after the recursive
  encode, a **share pass** groups subtrees by `(type, subtree_hash)`,
  keeps one representative, rewires every duplicate parent through a
  per-occurrence wrapper, and accepts the rewrite only if
  `Δmse ≤ Δcomplexity · λ` (snapshot-restore on rejection).
- `Memory.parent_index()` and `Memory.ref_count(node_id)` — DAG-aware
  multiplicity queries.
- `summary` and `validate` report `shared_nodes` and `max_ref_count`,
  and now flag orphan / dangling children.
- `agvm inspect` draws a blue ×N badge on any shared node.
- `apply_decay` first runs an **unshare** pass that copy-on-writes
  every node reachable through more than one parent, so the in-place
  level-2..6 mutations remain per-occurrence safe.

Schema for sharing alone is unchanged (Phase 3 introduced no new
fields): sharing is just "more than one `id` referencing the same
child id". Phase 4 later bumped the schema to **v2** to introduce the
optional `dims` field; the loader is tolerant of v1 files and
upgrades them silently with `dims=2`, so old single-tree memories
still load without modification.

The Phase 3 gallery snapshot lives at
[outputs/gallery.phase3.png](outputs/gallery.phase3.png).

A small hand-built demo memory exercises sharing end-to-end —
[memories/demo_shared_blobs.json](memories/demo_shared_blobs.json)
stores **one** canonical `gaussian_blob` referenced by **three**
`composition` wrappers (each with its own translate + scale). Render
and DAG diagram:

| Render (256×256) | DAG diagram |
|---|---|
| ![demo render](outputs/demo_shared_blobs.png) | ![demo DAG](outputs/demo_shared_blobs.dag.png) |

The canonical blob has `ref_count == 3`, total complexity is 10, and
the inspect diagram draws the shared node once with three inbound
edges and an `×3` badge.

To regenerate: `PYTHONPATH=. python3 scripts/build_phase3_demo.py`.

---

## What's new in Phase 4

Memories can now live in a **centered unit cube** instead of just the
unit square. A new `Memory.dims` field opts in to 3D:

* `dims=2` (default): existing `centered_unit_y_down` 2D frame, every
  prior pipeline behaves identically.
* `dims=3`: `centered_unit_cube_z_forward` — `x, y, z ∈ [-1, +1]`,
  with `z=+1` toward the viewer (foreground) and `z=-1` far away.

Key pieces:

- **Schema v2**, with a tolerant loader: v1 files load as v2 with
  `dims=2` automatically.
- **`FrameTransform`** gains optional `translate_z` / `scale_z`. They
  are only emitted in JSON when non-default, so 2D round-trips stay
  byte-clean.
- **`gaussian_blob_3d`** primitive: same 2D footprint as
  `gaussian_blob`, plus a `z` and `sigma_z` consumed by the 3D-aware
  compositor.
- **`render_rgbd(memory, size) -> (rgb_uint8, depth_float)`**: a new
  3D-aware renderer that collects every leaf, sorts back-to-front by
  effective depth (own z + ancestor `translate_z`), alpha-overs each
  contribution, and records the per-pixel z of the most-recent
  contributor whose alpha exceeded a threshold. The public
  `render_memory` automatically delegates here when `memory.dims==3`.
- **`encode_rgbd(rgb, depth, k=N)`**: a minimal RGB-D encoder that
  k-means-clusters pixels by depth and fits one `gaussian_blob_3d`
  per cluster (analytical mean color + spatial standard deviation).
  The result is a `dims=3` memory with an MDL `complexity` and the
  usual `mse`/`psnr`, plus a `depth_mse` metric.
- **CLI**: `agvm encode-rgbd RGB.png DEPTH.png [-k N]` and
  `agvm render-rgbd MEMORY.json [--depth-output ...]`. Render emits a
  pseudocolor depth PNG alongside the RGB reconstruction.

A hand-built RGB-D demo round-trips the whole pipeline:

| Synthetic RGB | Synthetic depth |
|---|---|
| ![rgbd input](outputs/demo_rgbd.input.png) | ![rgbd depth](outputs/demo_rgbd.input.depth.png) |

| Reconstruction | Reconstructed depth |
|---|---|
| ![rgbd recon](outputs/demo_rgbd.recon.png) | ![rgbd depth recon](outputs/demo_rgbd.depth.png) |

The encoded memory has `dims=3` and four `gaussian_blob_3d` children
under a `composition` root — one for the background plus one per
colored disk. Their stored z values place them in the correct
front-to-back order, so the depth pseudocolor cleanly recovers the
layered scene.

To regenerate: `PYTHONPATH=. python3 scripts/build_phase4_demo.py`.

---

## Limitations

- **3D is opt-in and minimal.** Phase 4 ships one new primitive
  (`gaussian_blob_3d`) and a depth-cluster encoder. No volumetric
  primitives, raymarching, or true 3D rotation — those are deferred.
- **No time/video.** All inputs are still frames (RGB or RGB-D).
- **No learned primitives.** The library is hand-built; anything
  outside it (true polygons, organic textures) falls back to
  `low_freq_field`.
- **No rotation in `frame_transform`** by the encoder yet (rendering
  supports it).
- **MDL constants are hand-tuned.** `λ = 1e-4` and the per-primitive
  base complexities are spec-level numbers, not learned.
- **Fitting grid is 96 px.** Periodic content at very high frequency
  could alias — handled with coarse-integer + fractional refinement
  passes, but not bullet-proof.

---

## Phased roadmap (forward look)

| Phase | Adds |
|---|---|
| 1 (shipped) | 2D primitives, encoder, decay, update, recall, CLI, tests |
| 2 (shipped) | residual-correction layers via `composition` + `gaussian_blob` |
| 3 (shipped) | reusable local sub-structures (one node referenced from many parents with different `frame_transform`) |
| 4 (shipped) | 3D frames (centered unit cube) + RGB-D encoder/renderer |
| 5 | event/time axes and decay over time |
| 6 | video, RGB-D, LiDAR; learned primitive proposals |

---

## Repository layout

```
agvm/                       # the package
  frame.py                  # coordinate convention + FrameTransform
  memory.py                 # Memory + Node + schema (incl. ref_count)
  io.py                     # save/load
  primitives.py             # primitive renderers + BASE_COMPLEXITY
  render.py                 # render_node / render_memory
  canonical.py              # canonicalization + subtree_hash (Phase 3)
  encoder.py                # analytical fitters + MDL search + share pass
  compare.py                # mse / psnr / ssim_lite / diff_image
  decay.py                  # ordered decay levels (with unshare CoW)
  update.py                 # add/remove interpretation
  recall.py                 # list / summarize / validate
  inspect.py                # labeled DAG diagram renderer
  gallery.py                # contact-sheet renderer
  cli.py                    # argparse entry point
sample_images/              # 12 synthetic targets + manifest.json
tests/                      # pytest suite
pyproject.toml
```
