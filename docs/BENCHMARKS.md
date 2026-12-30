# Benchmarks

Run in December 2026 with version 0.2.0a1. Raw numbers are in [`benchmarks/results`](../benchmarks/results).

## Method

- **Pictures:** 28 photos, the 24 of the [Kodak suite](https://r0k.us/graphics/kodak/) and four from scikit-image. They are reduced to 384 pixels on the long side.
- **Settings:** the defaults (`seed=0`) unless stated. The encoder was tuned on a few of these same photos, so results on other pictures may be slightly worse.
- **PSNR, SSIM:** pixel and local-structure agreement. Higher is better.
- **LPIPS:** learned perceptual distance. Lower is better.
- **CLIP:** similarity of the rendering and its original to a CLIP ViT-B/32 model.
- **Recognized:** how often CLIP finds the rendering closer to its own original than to the other 27. Guessing gives 4%. One photo is 3.6 points, and rebuilding with tiny numerical changes moved `medium` from 82% to 75%, so small differences mean nothing. It is a rough stand-in for a human judgment, not a replacement.
- **Bytes:** gzipped JSON without history and metrics.

## Detail levels

|  | parts | bytes (gzip) | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|---|---|
| structure only | 4 | 760 | 18.55 | 0.469 | 0.800 | 0.312 | 18% |
| sketch | 27 | 1576 | 20.68 | 0.500 | 0.637 | 0.380 | 25% |
| low | 63 | 2676 | 21.87 | 0.529 | 0.560 | 0.421 | 36% |
| medium | 155 | 5468 | 23.30 | 0.579 | 0.462 | 0.518 | 75% |
| high | 376 | 11910 | 24.75 | 0.646 | 0.359 | 0.660 | 96% |
| ultra | 843 | 25289 | 26.54 | 0.732 | 0.258 | 0.773 | 100% |
| medium, no structure stage | 154 | 4951 | 23.27 | 0.579 | 0.463 | 0.531 | 79% |
| medium, ellipses only | 157 | 5152 | 23.32 | 0.579 | 0.437 | 0.517 | 71% |
| medium, triangles only | 151 | 5292 | 22.84 | 0.562 | 0.447 | 0.502 | 79% |
| medium, focus 0.5 | 158 | 5564 | 23.31 | 0.580 | 0.461 | 0.508 | 71% |

- The structure stage earns its place mainly on graphics. On photos it adds little (last-but-three row).
- Mixing shapes is no better than ellipses alone on pixels, and ellipses score better on LPIPS. The recognition column differs by a few photos between variants, which is within noise.
- `--focus` did not improve the average.

## Compared with other tools

|  | shapes | bytes (gzip) | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|---|---|
| AGVM 0.2 medium | 152 | 5468 | 23.30 | 0.579 | 0.462 | 0.518 | 75% |
| 8x8 thumbnail | – | 192 | 18.58 | 0.471 | 0.857 | 0.268 | 11% |
| WebP, same bytes | – | 4866 | 29.01 | 0.835 | 0.179 | 0.847 | 100% |
| JPEG, same bytes | – | 4827 | 27.15 | 0.796 | 0.275 | 0.863 | 100% |
| BlurHash 4x3 | – | 28 | 16.33 | 0.448 | 0.889 | 0.286 | 7% |
| primitive (any shape) | 152 | 5065 | 23.24 | 0.584 | 0.424 | 0.585 | 89% |
| primitive (triangles) | 152 | 2792 | 22.74 | 0.563 | 0.453 | 0.531 | 79% |
| AGVM 0.1 | – | 1237 | 18.05 | 0.459 | 0.733 | 0.328 | 11% |

- **Version 0.1:** a gain of 5.3 dB, but with files over four times as large.
- **`primitive` with the same number of shapes:** level on PSNR and SSIM. `primitive` is slightly better on LPIPS, CLIP and recognition. On the same machine it took 3 to 4 seconds per Kodak photo, against about 2 for AGVM.
- **Codecs:** WebP and JPEG win by a wide margin at the same size. BlurHash and an 8×8 thumbnail are far smaller for a blurry preview.

## Forgetting

The curve for `medium` memories, scored against the original photo.

| strength | complexity | parts | bytes (gzip) | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 921 | 155 | 5468 | 23.30 | 0.579 | 0.462 | 0.518 | 75% |
| 0.0833 | 720 | 121 | 4659 | 22.69 | 0.563 | 0.489 | 0.485 | 61% |
| 0.1667 | 544 | 91 | 3699 | 22.14 | 0.545 | 0.520 | 0.452 | 54% |
| 0.25 | 393 | 66 | 2828 | 21.57 | 0.528 | 0.552 | 0.422 | 39% |
| 0.3333 | 275 | 45 | 2154 | 21.02 | 0.514 | 0.586 | 0.388 | 32% |
| 0.4167 | 186 | 30 | 1643 | 20.46 | 0.500 | 0.627 | 0.370 | 18% |
| 0.5 | 119 | 18 | 1247 | 19.84 | 0.489 | 0.668 | 0.358 | 18% |
| 0.5833 | 73 | 11 | 947 | 19.10 | 0.478 | 0.718 | 0.353 | 18% |
| 0.6667 | 44 | 7 | 704 | 18.31 | 0.468 | 0.753 | 0.337 | 14% |
| 0.75 | 17 | 4 | 423 | 17.26 | 0.460 | 0.819 | 0.312 | 7% |
| 0.8333 | 10 | 2 | 338 | 16.64 | 0.455 | 0.843 | 0.296 | 7% |
| 0.9167 | 1 | 1 | 203 | 14.85 | 0.439 | 0.901 | 0.246 | 11% |
| 1.0 | 1 | 1 | 203 | 14.85 | 0.439 | 0.901 | 0.246 | 11% |

Quality falls steadily, by about 0.5 to 0.7 dB per step up to 60%, with no cliff. Recognition falls much faster: from 75% to 32% at one third strength. [The evaluation](EVALUATION.md) looks at this in more detail, including `high` memories, which last longer.

Experimental styles that wear shapes down are compared in [DEGRADATION.md](DEGRADATION.md).

## What counts as important?

Each ranking forgets the same `medium` memories on the same complexity budgets. Scores are averaged over the 11 strengths between 0 and 1.

|  | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|
| error | 19.44 | 0.494 | 0.680 | 0.365 | 25% |
| contrast | 19.37 | 0.494 | 0.680 | 0.367 | 24% |
| structure | 19.37 | 0.492 | 0.683 | 0.360 | 23% |
| saliency | 19.40 | 0.494 | 0.679 | 0.369 | 25% |
| combined | 19.35 | 0.492 | 0.681 | 0.362 | 23% |
| area | 17.17 | 0.461 | 0.713 | 0.344 | 17% |
| recency | 17.10 | 0.465 | 0.708 | 0.341 | 15% |
| random | 16.03 | 0.452 | 0.745 | 0.332 | 13% |
| backward | 19.54 | 0.494 | 0.687 | 0.364 | 24% |

| Ranking | Rule |
|---|---|
| `error` | Squared pixel error restored |
| `contrast` | Error, weighted toward areas of high local contrast |
| `structure` | Error at several blur scales, so large layout counts more |
| `saliency` | Error, weighted toward areas that stand out |
| `combined` | All of the above |
| `area`, `recency`, `random` | Baselines: smallest first, newest first, any order |
| `backward` | `error`, but found by deleting from the full picture instead of building up from nothing |

- Every model beats every baseline, by 2.2 dB or more. **Ranking by contribution matters.**
- The five models are nearly tied. Compared photo by photo, `error` leads the others by about 0.1 dB, and no other model is reliably better on LPIPS or CLIP. **Weighting by contrast, structure or saliency did not help.** `error` is therefore the default.
- `backward` is 0.08 dB better on PSNR and slightly worse on LPIPS. The direction hardly matters.

![The same three memories at 60% forgotten, under seven rankings](images/importance.jpg)

PSNR favors `error` by construction, since both measure pixel error. That is why the LPIPS and CLIP results matter here, and they show no advantage for the alternatives either.

## Speed

Mean milliseconds over six Kodak photos at full size, on an Apple M5 Pro (Python 3.12, NumPy 2.5, four BLAS threads).

|  | encode | render at 512² | 13 decay steps |
|---|---|---|---|
| structure only | 790 | 28 | 14 |
| sketch | 812 | 50 | 33 |
| low | 1082 | 59 | 100 |
| medium | 1707 | 78 | 311 |
| high | 3756 | 99 | 968 |
| ultra | 11523 | 171 | 2574 |

Profiling showed that most of the time went into evaluating every candidate shape on the whole picture. Version 0.2.0a1 looks only at the pixels a shape can touch. That is 3.7 times faster at `medium` and 8 times at `ultra`, with the same quality, and a test checks that scores do not change.

A fixed seed gives the same result on the same machine with the same library versions. Across machines, tiny rounding differences can lead to a different but equally good set of shapes.

What could help next, in order of likely gain:

1. Score the first round of random proposals in groups by location. They are still evaluated on the whole grid.
2. Move `shapes.coverage` to compiled code as an optional extra. It takes about a third of the time.
3. Fit several regions in parallel. This changes results and would need a new seed rule.

## Reproduce

```bash
pip install -e ".[bench]"
python benchmarks/run.py fetch
python benchmarks/run.py all --primitive /path/to/primitive --baseline /path/to/folder-with-agvm-0.1
python benchmarks/semantics.py run
```

Without the `bench` extras, the LPIPS, CLIP and recognition columns are skipped. Recent versions of PyTorch refuse the old format of the AlexNet weights that LPIPS downloads, and the script then says so.
