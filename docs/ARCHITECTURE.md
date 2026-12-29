# Architecture

```
picture ──images──▶ encoder ──▶ Memory (graph of nodes) ──io──▶ JSON
                      │              │
      fitters ────────┤              ├── render ──▶ pixels at any size
      shapefit ───────┤              ├── decay ───▶ a simpler Memory
      sharing ────────┘              └── update ──▶ named concepts
```

| Module | Job |
|---|---|
| `images` | Load any picture as RGB: EXIF rotation, transparency, 16-bit, grayscale |
| `encoder` | Run the two encoding stages and score the result |
| `fitters` | Stage 1: closed-form fits of whole-image structure |
| `shapefit` | Stage 2: place shapes one at a time |
| `sharing`, `canonical` | Store repeated structure once |
| `primitives`, `shapes`, `render` | Draw nodes |
| `decay`, `importance` | Rank parts and forget them |
| `styles` | Experimental: how a shape wears out before it is forgotten |
| `memory`, `io`, `recall`, `update` | Data model, files, checks, concepts |
| `rgbd` | Experimental color + depth layers |
| `cli`, `animation`, `gallery`, `inspect` | Command line and pictures of memories |

## Coordinates

The center of the picture is `(0, 0)`. Both axes run from -1 to 1, with `y` pointing **down**. No pixel sizes are stored in the geometry, which is why a memory can be drawn at any size. The source size is kept in `metrics.source_size` only as a default.

A node may carry a `frame_transform`. A child point is scaled, then rotated, then translated into its parent's frame.

## Encoding

Every choice minimizes `error + λ × complexity`, where complexity is roughly the number of parameters.

1. **Structure.** Simple explanations of the whole image are tried first: flat color, gradients, stripes, checkerboards, dot grids, splits, a coarse color field. Splits recurse up to `max_depth`.
2. **Shapes.** On a small working copy, the encoder proposes hundreds of ellipses, triangles, rectangles and soft blobs where the error is largest, refines the best few by hill climbing, and keeps the winner. The best color for a shape has a closed form. Colors of all shapes are re-solved together from time to time, and small final passes adjust everything jointly. Shapes that no longer pay for their complexity are dropped.
3. **Sharing.** Identical or near-identical shapes are merged into one node drawn several times, if that lowers the score.

A fixed `seed` gives the same memory on the same machine and library versions, byte for byte except for the time stamps in `history`. New nodes get the next free number (`n0`, `n1`, …), and a memory never reuses one.

## Forgetting

`decay_series(memory, strengths)` works from the memory alone:

1. Render the memory as the reference.
2. Build versions of the bottom structure from full to one flat color.
3. Starting from one color, repeatedly add back the layer or structure upgrade that restores the most picture per unit of complexity, with colors re-solved each time. This yields a full ranking.
4. For strength *s*, keep the first part of the ranking that fills `C × (1 − s)³` of the complexity *C*.

Because every strength is a cut through one ranking, a forgotten layer never returns and complexity never rises. Evidence of a concept counts four times as much. Concept nodes are always kept.

"Restores the most picture" is set by the importance model: `error` (default), `contrast`, `structure`, `saliency` or `combined`. See the [benchmarks](BENCHMARKS.md) for why `error` is the default.

### Styles (experimental)

`style` changes what happens to shapes near the cut; the ranking stays the same.

- **Gradual styles** (`soften`, `fade`, `desaturate`, `simplify`, `progressive`, or several joined with `+`) keep everything `remove` keeps, plus the shapes that were just cut. Those age from 0 to 1 over `spread` further budgets and then disappear.
- **`defocus`** keeps exactly what `remove` keeps and blurs all of it. The blur grows with the average distance between the remaining shapes. It is written into the shapes: larger ones get soft edges, and ones smaller than the blur become faint blobs.

Colors are solved again in every style. [DEGRADATION.md](DEGRADATION.md) has the test.

## File format (schema 3)

```jsonc
{
  "schema_version": 3,
  "dims": 2,                      // 3 for color + depth memories
  "root_id": "n0",
  "nodes": {
    "n0": {"type": "composition", "children": ["n1", "n2"]},
    "n1": {"type": "constant_color", "params": {"rgb": [0.9, 0.9, 0.8]}},
    "n2": {"type": "ellipse", "params": {"center": [0, 0], "radii": [0.5, 0.3],
           "rotate": 0.2, "color": [0.8, 0.1, 0.1], "alpha": 1.0}}
  },
  "metrics": {},                  // quality when encoded
  "history": []                   // what was done to it
}
```

| Type | Draws |
|---|---|
| `constant_color`, `linear_gradient`, `radial_gradient`, `low_freq_field` | Color fields |
| `axis_threshold`, `line_threshold` | One child on each side of a line. Child 0 is the side at or above the threshold |
| `checkerboard`, `square_wave`, `dot_grid` | Repeating patterns |
| `ellipse`, `triangle`, `rectangle`, `gaussian_blob` | One shape |
| `gaussian_blob_3d` | A soft blob with depth |
| `residual_field` | A small correction added on top |
| `composition` | Children painted back to front |
| `interpretation` | Nothing. It names evidence by node id |

Files are strict JSON (an infinite PSNR is stored as `null`) and are replaced atomically. Loading rejects unknown versions, missing nodes and cycles with a `MemoryFormatError`. Schemas 1 and 2 still load.

**Schema 4** adds one optional shape parameter, `soft`, from 0 to 1: the share of the radius over which the edge fades. It is written only when a memory uses it, so files made with the default style stay at schema 3.
