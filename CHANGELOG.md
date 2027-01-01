# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2027-01-01

More ways to forget, side by side, and a demo tested with real touches.

### Added

- **Experimental styles of forgetting**: `soften`, `fade`, `desaturate`,
  `simplify`, `progressive` and `defocus`, with `--style` and `--spread` for
  `decay` and `forget`, and `style=` in `decay_series()`.
- `agvm styles`: every style at several strengths on one sheet.
- Demo: choose a style, and compare two side by side at equal strength or
  equal error.
- A test of these styles on 84 new CC0 photos, judged by two vision models.
  Gradual styles did not beat removal, `defocus` did, and plain blur beat both
  (`docs/DEGRADATION.md`).
- A study with people, ready to run (`study/`).
- A getting started guide for every kind of device, and tests on Windows and
  macOS.
- Demo: a camera button on Android, whose photo picker has none.
- Scripts that do the phone checklist with real touches (`demo/iphone`,
  `demo/android.py`).

### Changed

- Memories with softened edges are written as schema 4, which 0.2 cannot
  read. All others are still written as schema 3.
- Node ids are counted instead of random. The same picture and settings now
  give the same file on the same machine, apart from time stamps.

### Fixed

- Damaged or hostile memory files are refused at once with a clear message.
  Before, a file of 2 KB could keep the renderer busy for hours, a packed one
  could fill memory, and missing or unknown parts failed only when drawn.
- The command line no longer shows false "divide by zero" and "overflow"
  warnings from some NumPy versions on newer Macs.
- Demo: on an iPhone the strip moved only by its narrow handle. Now all of it
  can be dragged.
- Demo: pictures turned blank when the browser dropped its graphics memory.

### Known limits

- The demo is tested on a physical iPhone and iPad. On Android only an emulator
  was available, so a real Android phone is untested.

Default results are the same as in 0.2.0a1. A test compares them with stored
output of that version.

## [0.2.0a1] - 2026-12-30

Memories of photographs can now be recognized by a vision model, and
forgetting is gradual.

### Added

- Shape placement with ellipses, triangles, rectangles and soft blobs. Choose
  a level with `--detail` or a budget with `--shapes`, `--kinds`, `--focus`
  and `--seed`.
- `agvm forget`: animate a picture being forgotten (GIF, WebP or a strip).
- `decay_series()` and `decay --strength 0..1`, with five importance models.
- Compressed memories (`.json.gz`), `--version`, SSIM in `compare`.
- A browser demo with upload, editing and labels.
- Benchmarks, a test of what stays recognizable, and architecture,
  evaluation and related-work documents.

### Changed

- **Decay is rewritten.** Parts are ranked by how much of the picture they
  restore for their cost, and remaining colors adapt. `--level N` now means
  strength N/6, so results differ from 0.1.
- **`encode` produces shapes by default.** `--mode structure` gives the 0.1
  style. `medium` files are larger and take longer to make than 0.1 files.
- File format is schema 3. Files from 0.1 load; 0.1 cannot read new files.
- `validate` no longer writes files unless asked. `gallery` encodes the
  bundled samples when no memories are given.
- RGB-D encoding uses a backdrop plus one shape per depth layer.
- Sample images are part of the installed package.

### Fixed

- Decay could raise complexity, leave orphan nodes, do nothing for several
  levels, end on an arbitrary color, and shift 3D positions.
- `--max-residuals` acted as an on/off switch.
- Repeated objects in real pictures were never shared.
- EXIF rotation was ignored, transparency turned black, and grayscale, RGBA
  and 16-bit arrays failed or were misread.
- 3D rendering ignored the position and scale of parent nodes.
- Files could contain `Infinity`, which is not valid JSON, and an interrupted
  save could destroy an existing file.
- `validate` and `gallery` crashed outside a source checkout.
- Common mistakes on the command line printed a traceback. They now print one
  line and exit with status 2.
- Broken README images, and documentation that disagreed with the code about
  transform order and threshold children.

## [0.1.0] - 2026-04-30

Initial public release.

### Added

- **Phase 1 — Primitive library & analytical fitter.** 13 parametric
  primitives (uniform, gradients, threshold splits, periodic stripes/dots,
  blobs, polygons, low-frequency noise, etc.) expressed in relative
  `[-1, 1]` center-origin coordinates. Fast analytical fitter with an
  MDL-style score (`mse + λ·complexity`).
- **Phase 2 — Residual correction layers.** Additive residual children
  refine a parent fit without mutating it.
- **Phase 3 — Shared sub-structure (DAG memories).** Canonicalization +
  subtree hashing collapse repeated structure into reusable nodes;
  ref-counted shared blobs visualised by `agvm inspect`.
- **Phase 4 — Opt-in 3D / depth-bearing memories.** `encode-rgbd` /
  `render-rgbd` round-trip RGB + depth maps with `dims=3`.
- **Ordered decay.** Six-level simplification ladder (drop residuals,
  quantise palette, coarsen periodics, collapse near-uniform thresholds,
  …, mean colour) that strictly does not increase complexity.
- **Concept overlay.** `update` attaches interpretation nodes that point
  at evidence by id without editing the evidence.
- **CLI.** 12 subcommands: `encode`, `render`, `encode-rgbd`,
  `render-rgbd`, `compare`, `decay`, `update`, `summary`, `recall`,
  `gallery`, `inspect`, `validate`.
- **Test suite.** 70 tests across 14 files covering primitives, encoder,
  round-trips, decay, residuals, sharing, 3D, recall, gallery, inspect,
  and CLI smoke tests.
- **Documentation.** Comprehensive README covering coordinate convention,
  memory schema v2, primitives table, CLI reference, and per-phase
  changelogs.

[Unreleased]: https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/compare/v0.2.0a1...v0.3.0
[0.2.0a1]: https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/compare/v0.1.0...v0.2.0a1
[0.1.0]: https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/releases/tag/v0.1.0
