# Related work

Checked in December 2026. This is a survey of the obvious neighbors, not a systematic literature review. For work marked † only the abstract or a summary was read.

## Drawing pictures with shapes

- [primitive](https://github.com/fogleman/primitive) adds one shape at a time by hill climbing and leaves it unchanged afterwards. AGVM's second stage uses the same basic idea. In [our tests](BENCHMARKS.md) the two are about equally faithful with the same number of shapes, and `primitive` scores slightly better on perceptual measures.
- [Geometrize](https://github.com/Tw1ddle/geometrize-lib) is based on `primitive` and exports shapes as SVG or JSON. Storing shapes as data is therefore not new.
- [SQIP](https://github.com/axe312ger/sqip) uses `primitive` for tiny blurred placeholders. [ThumbHash](https://github.com/evanw/thumbhash) and BlurHash serve the same need in far fewer bytes. Use one of those for placeholders.
- [LIVE](https://arxiv.org/abs/2206.04655)† and [layered vectorization via semantic simplification](https://arxiv.org/abs/2406.05404)† optimize Bézier layers. The second builds from coarse semantic structure to fine detail, and so has a better notion of structure than AGVM.
- [GaussianImage](https://arxiv.org/abs/2403.08551)† fits 2D Gaussians and aims at compression and fast decoding, which AGVM does not.

## Simplifying by importance

- DeCarlo and Santella's [Stylization and Abstraction of Photographs](https://history.siggraph.org/?p=118471)† (2002) used eye tracking to decide what to keep in a hierarchical picture. It is the closest ancestor of the forgetting idea, and its importance signal comes from real viewers.
- Pruning parts of vector graphics is common practice; [Lang-SVG](https://arxiv.org/html/2611.15941)†, for instance, simplifies by depth in a tree and keeps labeled nodes.

## Forgetting as a subject

- [Echoes of the Prior](https://arxiv.org/abs/2606.12340)† decays the *weights* of a 3D reconstruction network and presents the result as an installation. AGVM decays an explicit picture description.

## What is distinctive

No single ingredient is new. We did not find another tool that combines these:

1. a finished picture stored as an editable program,
2. one fixed order of forgetting computed from that program alone, so every strength is a subset of the previous one,
3. colors re-solved at each step, so what remains stands in for what was lost,
4. names that protect their evidence and outlast it.

That is a claim about the combination, and only as far as we looked. It should be described as a tool and a creative idea, not as a research result.

## What we cannot claim

- better shape fitting than existing tools,
- competitive compression,
- agreement with what people notice or remember. No human study was done, and our perceptual importance models did not beat plain pixel error.
