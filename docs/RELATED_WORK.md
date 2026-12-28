# Related work

Checked in December 2026. This covers the closest neighbors we found; it is not a systematic review. We read the relevant sections of the papers unless marked † (abstract or summary only).

## Established techniques that AGVM uses

**Drawing a picture with shapes, one at a time.** [primitive](https://github.com/fogleman/primitive) does this by hill climbing. AGVM's shape stage uses the same basic idea. In [our tests](BENCHMARKS.md) `primitive` is as faithful with the same number of shapes and slightly better on perceptual measures. [Geometrize](https://github.com/Tw1ddle/geometrize-lib) builds on it and already exports shapes as JSON.

**Placing shapes where the error is largest, coarse to fine.** [LIVE](https://arxiv.org/abs/2206.04655) adds Bézier paths this way. [Layered vectorization via semantic simplification](https://arxiv.org/abs/2406.05404) first simplifies the picture with a diffusion model and fits the simplest version first, so its early layers follow whole objects. AGVM has nothing comparable: its early shapes follow pixel error.

**Ranking shapes by contribution and removing the weakest.** This is not new either.

- [Optimize & Reduce](https://arxiv.org/abs/2312.11334) scores each vector shape by how much the picture degrades without it, drops the lower half, and optimizes the rest again.
- [PRoGS](https://arxiv.org/abs/2409.01761) sorts the splats of a finished 3D scene by contribution, so that any prefix of the list is a usable scene.
- [Learning Deep Sketch Abstraction](https://arxiv.org/abs/1804.04804) trains an agent to drop the sketch strokes that matter least for recognition. Its signal is a classifier, which is closer to meaning than AGVM's pixel error.

**Keeping what viewers look at.** DeCarlo and Santella's [Stylization and Abstraction of Photographs](https://www.eecs.umich.edu/courses/eecs498-2/papers/stylization-abstraction.pdf) (2002) cuts a photo into a tree of regions and removes whatever a perceptual model, fed with a viewer's recorded eye movements, predicts that viewer did not see.

**Protecting named parts.** [Lang-SVG](https://arxiv.org/html/2611.15941)† excludes labeled nodes from pruning and merging while it builds an SVG.

**Compact pictures.** [GaussianImage](https://arxiv.org/abs/2403.08551) targets compression and fast decoding with 2D Gaussians. [SQIP](https://github.com/axe312ger/sqip), [ThumbHash](https://github.com/evanw/thumbhash) and BlurHash make placeholders. AGVM does not compete with any of them on size.

**Forgetting as a subject.** [Echoes of the Prior](https://arxiv.org/abs/2606.12340) (2026) damages the weights of a 3D reconstruction network and lets viewers adjust the decay. Its authors call the link to the brain an artistic analogy, not a mechanism. The same holds for AGVM.

**Controlling abstraction.** [CLIPasso](https://arxiv.org/abs/2202.05822) sets the abstraction of a sketch by its number of strokes and tested recognition with 121 people. We borrow from that design in our [evaluation plan](EVALUATION.md).

## What AGVM adds, as an experiment

We did not find a tool that puts these together:

1. **Forgetting works on the saved file alone.** The order is computed from the JSON program, without the original picture. PRoGS uses its training views, Optimize & Reduce its target image.
2. **Every strength is a cut through one order,** so stronger forgetting only ever removes. The bottom color field is simplified within the same order.
3. **Remaining colors are solved again** at each cut to stand in for what was lost.
4. **Names are part of the program.** A person can attach a name to parts. It delays their loss and stays when they are gone.

Items 1 to 3 are modest engineering steps on known ideas. Item 4 is mainly a creative device. We present the combination as a tool to experiment with, not as a research result.

## What we do not claim

- That AGVM models human memory. "Memory" and "forgetting" are metaphors for a file and a pruning order.
- Better shape fitting or compression than existing tools.
- That importance here matches what people notice. No human study has been done, and our contrast, structure and saliency rankings did not beat plain pixel error.
- That shapes keep meaning better than other kinds of simplification. In [our test](EVALUATION.md), blur did better.
