# Does gradual degradation beat removing shapes?

## Plan (written before the test)

Settings were chosen on 28 development photos (`tune` and `tune2` in [`benchmarks/degradation.py`](../benchmarks/degradation.py)). The 84 test photos had not been scored when this section was committed.

**Outcome.** *Subject named*: the share of pictures for which a model picks the right one of 84 descriptions, averaged over two models (CLIP ViT-B/32 and SigLIP ViT-B/16) and nine levels. Hard removal at strengths 10% to 90% sets the levels. Every other method is matched to it, photo by photo, at equal error (PSNR) or equal file size (gzipped).

**Test.** The paired difference over photos, with a 95% bootstrap interval and a sign-flip p-value, corrected for six comparisons (Holm). A hypothesis counts as supported only if the corrected p is below 0.05 and the difference has the stated sign.

| | Hypothesis | What we expect from tuning |
|---|---|---|
| H1 | `defocus` beats `remove` at equal error | Supported (+14 points on the development photos) |
| H2 | `defocus` beats `remove` at equal size | Supported, smaller (+5) |
| H3 | `progressive` beats `remove` at equal error | Not supported (0) |
| H4 | `progressive` beats `remove` at equal size | Not supported; probably worse (-5) |
| H5 | `defocus` beats a plain blur of the full memory at equal error | Not supported; blur is probably better (-9) |
| H6 | `defocus` by importance beats `defocus` in random order at equal size | Supported |

Everything else in the report is description, not a finding.
