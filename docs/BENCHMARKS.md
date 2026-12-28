# Benchmarks

Run in December 2026 with version 0.2.0a1. Raw numbers are in [`benchmarks/results`](../benchmarks/results).

## Method

- **Pictures:** 28 photos, the 24 of the [Kodak suite](https://r0k.us/graphics/kodak/) and four from scikit-image. They are reduced to 384 pixels on the long side.
- **Settings:** the defaults (`seed=0`) unless stated. The encoder was tuned on a few of these same photos, so results on other pictures may be slightly worse.
- **PSNR, SSIM:** pixel and local-structure agreement. Higher is better.
- **LPIPS:** learned perceptual distance. Lower is better.
- **CLIP:** similarity of the rendering and its original to a CLIP ViT-B/32 model.
- **Recognized:** how often CLIP finds the rendering closer to its own original than to the other 27. Guessing gives 4%. It is a rough stand-in for a human judgment, not a replacement.
- **Bytes:** gzipped JSON without history and metrics.

## Detail levels

|  | parts | bytes (gzip) | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|---|---|
| structure only | 4 | 760 | 18.55 | 0.469 | 0.800 | 0.312 | 18% |
| sketch | 27 | 1577 | 20.68 | 0.500 | 0.639 | 0.380 | 25% |
| low | 63 | 2674 | 21.88 | 0.529 | 0.560 | 0.420 | 36% |
| medium | 154 | 5448 | 23.30 | 0.579 | 0.462 | 0.533 | 82% |
| high | 374 | 11870 | 24.74 | 0.646 | 0.363 | 0.654 | 96% |
| ultra | 838 | 25142 | 26.45 | 0.730 | 0.258 | 0.776 | 100% |
| medium, no structure stage | 155 | 4987 | 23.25 | 0.578 | 0.461 | 0.523 | 75% |
| medium, ellipses only | 157 | 5152 | 23.32 | 0.579 | 0.437 | 0.517 | 71% |
| medium, triangles only | 151 | 5276 | 22.83 | 0.562 | 0.450 | 0.497 | 71% |
| medium, focus 0.5 | 158 | 5555 | 23.30 | 0.580 | 0.461 | 0.516 | 75% |

- The structure stage earns its place mainly on graphics. On photos it adds little (last-but-three row).
- Mixing shapes is no better than ellipses alone on pixels, and ellipses score better on LPIPS. Mixed shapes were recognized more often (82% against 71%), which is a difference of three photos.
- `--focus` did not improve the average.

## Compared with other tools

|  | shapes | bytes (gzip) | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|---|---|
| AGVM 0.2 medium | 152 | 5448 | 23.30 | 0.579 | 0.462 | 0.533 | 82% |
| 8x8 thumbnail | – | 192 | 18.58 | 0.471 | 0.857 | 0.268 | 11% |
| WebP, same bytes | – | 4846 | 29.01 | 0.835 | 0.179 | 0.845 | 100% |
| JPEG, same bytes | – | 4802 | 27.13 | 0.795 | 0.278 | 0.862 | 100% |
| BlurHash 4x3 | – | 28 | 16.33 | 0.448 | 0.889 | 0.286 | 7% |
| primitive (any shape) | 152 | 5053 | 23.21 | 0.583 | 0.423 | 0.590 | 89% |
| primitive (triangles) | 152 | 2788 | 22.72 | 0.562 | 0.452 | 0.515 | 82% |
| AGVM 0.1 | – | 1236 | 18.05 | 0.459 | 0.733 | 0.328 | 11% |

- **Version 0.1:** a gain of 5.3 dB, but with files over four times as large.
- **`primitive` with the same number of shapes:** level on PSNR and SSIM. `primitive` is slightly better on LPIPS, CLIP and recognition. It is also about twice as fast (3–4 s against about 6 s).
- **Codecs:** WebP and JPEG win by a wide margin at the same size. BlurHash and an 8×8 thumbnail are far smaller for a blurry preview.

## Forgetting

The curve for `medium` memories, scored against the original photo.

| strength | complexity | parts | bytes (gzip) | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 919 | 154 | 5448 | 23.30 | 0.579 | 0.462 | 0.533 | 82% |
| 0.0833 | 719 | 120 | 4665 | 22.68 | 0.563 | 0.489 | 0.504 | 68% |
| 0.1667 | 539 | 90 | 3659 | 22.15 | 0.546 | 0.521 | 0.469 | 57% |
| 0.25 | 394 | 65 | 2853 | 21.61 | 0.530 | 0.554 | 0.427 | 43% |
| 0.3333 | 275 | 45 | 2165 | 21.04 | 0.514 | 0.588 | 0.396 | 29% |
| 0.4167 | 186 | 30 | 1654 | 20.47 | 0.500 | 0.625 | 0.382 | 25% |
| 0.5 | 119 | 19 | 1234 | 19.82 | 0.488 | 0.669 | 0.365 | 18% |
| 0.5833 | 72 | 11 | 932 | 19.09 | 0.478 | 0.717 | 0.349 | 14% |
| 0.6667 | 47 | 7 | 741 | 18.46 | 0.470 | 0.754 | 0.336 | 14% |
| 0.75 | 17 | 4 | 422 | 17.26 | 0.459 | 0.818 | 0.313 | 7% |
| 0.8333 | 10 | 2 | 338 | 16.64 | 0.455 | 0.843 | 0.296 | 7% |
| 0.9167 | 1 | 1 | 203 | 14.85 | 0.439 | 0.900 | 0.246 | 11% |
| 1.0 | 1 | 1 | 203 | 14.85 | 0.439 | 0.900 | 0.246 | 11% |

Quality falls steadily, by about 0.5 to 0.7 dB per step up to 60%, with no cliff. Recognition falls much faster: from 82% to 29% at one third strength. What survives longer is color and layout rather than the identity of the subject.

## What counts as important?

Each ranking forgets the same `medium` memories on the same complexity budgets. Scores are averaged over the 11 strengths between 0 and 1.

|  | PSNR | SSIM | LPIPS ↓ | CLIP | recognized |
|---|---|---|---|---|---|
| error | 19.46 | 0.495 | 0.680 | 0.371 | 27% |
| contrast | 19.37 | 0.494 | 0.680 | 0.371 | 27% |
| structure | 19.38 | 0.492 | 0.683 | 0.366 | 25% |
| saliency | 19.39 | 0.494 | 0.680 | 0.373 | 26% |
| combined | 19.36 | 0.492 | 0.682 | 0.370 | 26% |
| area | 17.18 | 0.462 | 0.711 | 0.345 | 17% |
| recency | 17.13 | 0.465 | 0.707 | 0.343 | 16% |
| random | 16.03 | 0.452 | 0.746 | 0.330 | 14% |
| backward | 19.54 | 0.495 | 0.687 | 0.370 | 25% |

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
| structure only | 817 | 31 | 18 |
| sketch | 1102 | 62 | 43 |
| low | 2114 | 74 | 117 |
| medium | 6299 | 96 | 405 |
| high | 21410 | 160 | 1589 |
| ultra | 91877 | 222 | 3645 |

## Reproduce

```bash
pip install -e ".[bench]"
python benchmarks/run.py fetch
python benchmarks/run.py all --primitive /path/to/primitive --baseline /path/to/folder-with-agvm-0.1
```

Without the `bench` extras, the LPIPS, CLIP and recognition columns are skipped.
