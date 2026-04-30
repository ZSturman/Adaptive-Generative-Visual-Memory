# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.1.0]: https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/releases/tag/v0.1.0
