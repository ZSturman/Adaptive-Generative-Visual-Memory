# Does gradual degradation beat removing shapes?

**Short answer.** Wearing shapes down one by one (softening, fading, graying, simplifying) gives no useful gain over removing them. Putting *all* remaining shapes out of focus does help vision models recognize the subject, but a plain blur helps them more. Whether people agree is unknown: the [study](../study/README.md) is ready but has not been run.

![Recognition by level for plain blur, defocus and removal](images/degradation.svg)

![Every style at the same error as 40% removal](images/styles.jpg)

*Each row has the same error against the original.*

**What kind of statement is what?**

| Statement | Status |
|---|---|
| `defocus` beats `remove` for two vision models, at equal error and equal size | Shown in a planned test on 84 photos |
| Gradual styles do not beat `remove` by a useful amount | Shown for `progressive` in the planned test. For the other styles, description only |
| Plain blur beats all styles at equal error | Shown for `defocus` in the planned test. For the others, description only |
| LPIPS rewards sharp edges even when they are in the wrong place | Hypothesis that fits the data |
| People recognize more with `defocus` | Hypothesis. The [study](../study/CHECKLIST.md) is prepared, not run |
| Any of this resembles human forgetting | Not claimed and not tested |

## The styles

`remove` is the default and has not changed. The others are experimental: `agvm decay|forget --style NAME`, or `agvm styles photo.jpg -o sheet.png` for all of them.

| Style | What happens | Verdict |
|---|---|---|
| `remove` | Shapes vanish, least important first | The default |
| `defocus` | The same shapes stay, but all of them blur as detail is lost | **An advantage for the models** at equal error and equal size. A softer look that LPIPS rates worse. Unproven for people |
| `soften` | Edges blur before a shape goes | A gentler fade. Any gain is about 1 point, too small to matter |
| `fade` | Shapes turn transparent before they go | No gain, and worse at equal size. Useful as an effect: nothing pops in an animation |
| `desaturate` | Shapes turn gray before they go | No gain, and slightly worse at equal size. A distinct look, with gray patches |
| `simplify` | Corners round off, then outlines dissolve | No gain, and hard to tell from `remove`. Neither useful nor distinct |
| `progressive` | The last four together | No gain, and clearly worse at equal size. An effect only |

"Distinct look" is our own judgment from the pictures above. The rest is measured below.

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

## Results of the test

84 photos, 7 kinds, 9 levels, run once with the code and settings of commit `66dffba`, which holds the plan above. The test photos share no file with the 28 development photos, and no setting was changed afterwards. The models named 99% of the original photos and 88% of the undamaged memories.

| | Comparison | At equal | Difference, points (95% interval) | p (Holm) | Hypothesis |
|---|---|---|---|---|---|
| H1 | `defocus` − `remove` | error | **+15.5** (+12.5 to +18.4) | 0.0006 | Supported |
| H2 | `defocus` − `remove` | size | **+9.1** (+6.5 to +11.7) | 0.0006 | Supported |
| H3 | `progressive` − `remove` | error | 0.0 (−1.2 to +1.2) | 1.0 | Not supported |
| H4 | `progressive` − `remove` | size | **−5.9** (−7.2 to −4.6) | 0.0006 | Not supported: it is worse |
| H5 | `defocus` − blurred memory | error | **−15.3** (−19.2 to −11.5) | 0.0006 | Not supported: blur is better |
| H6 | `defocus` − `defocus` in random order | size | **+22.1** (+18.4 to +25.7) | 0.0006 | Supported |

0.0006 is the smallest value this test can give. All six came out as expected from tuning, and H1 holds for each model alone (+14.3 and +16.7).

### At equal error

| Method | Named | vs `remove` | SSIM | LPIPS (lower is closer) | Bytes | Parts |
|---|---|---|---|---|---|---|
| `remove` | 31.0% | | 0.472 | 0.626 | 3509 | 87 |
| `soften` | 32.3% | +1.3 (+0.2 to +2.4) | 0.473 | 0.643 | 3654 | 88 |
| `soften`, four times slower | 33.2% | +2.2 (+0.3 to +4.0) | 0.475 | 0.654 | 3791 | 91 |
| `fade` | 31.3% | +0.3 (−0.8 to +1.5) | 0.472 | 0.628 | 4215 | 105 |
| `desaturate` | 32.3% | +1.3 (−0.3 to +2.9) | 0.480 | 0.622 | 4108 | 106 |
| `simplify` | 31.0% | −0.1 (−1.3 to +1.1) | 0.472 | 0.634 | 3610 | 96 |
| `progressive` | 31.0% | 0.0 (−1.2 to +1.2) | 0.473 | 0.636 | 4430 | 116 |
| **`defocus`** | **46.5%** | **+15.5 (+12.4 to +18.4)** | 0.470 | 0.721 | 4075 | 97 |
| `remove`, random order * | 56.1% | +25.1 (+20.6 to +29.8) | 0.506 | 0.498 | 9331 | 287 |
| Blurred photo | 62.1% | +31.1 (+27.1 to +34.9) | 0.466 | 0.784 | – | – |
| Blurred memory | 61.8% | +30.8 (+26.9 to +34.6) | 0.464 | 0.784 | – | – |
| Downsampled photo | 60.9% | +29.9 (+26.2 to +33.7) | 0.463 | 0.784 | – | – |
| Downsampled memory | 59.7% | +28.7 (+24.9 to +32.5) | 0.462 | 0.783 | – | – |

\* Random order often jumps past the target error: a quarter of its cells miss by more than 0.5 dB (4.1 dB at worst). Leaving those out does not change the picture (+26.6). Its high score is explained below.

### At equal file size

| Method | Named | vs `remove` | LPIPS | PSNR |
|---|---|---|---|---|
| `remove` | 31.0% | | 0.626 | 19.00 |
| `soften` | 31.8% | +0.8 (−0.4 to +2.1) | 0.647 | 18.94 |
| `soften`, four times slower | 32.0% | +1.0 (−0.8 to +2.7) | 0.662 | 18.82 |
| `fade` | 26.9% | −4.2 (−5.6 to −2.8) | 0.647 | 18.74 |
| `desaturate` | 29.2% | −1.8 (−3.0 to −0.5) | 0.635 | 18.79 |
| `simplify` | 30.5% | −0.5 (−1.8 to +0.7) | 0.637 | 18.96 |
| `progressive` | 25.1% | −5.9 (−7.2 to −4.6) | 0.661 | 18.66 |
| **`defocus`** | **40.1%** | **+9.1 (+6.5 to +11.7)** | 0.742 | 18.58 |
| `remove`, random order | 14.9% | −16.1 (−19.2 to −12.8) | 0.696 | 14.96 |
| Downsampled WebP | 89.8% | +58.8 (+54.8 to +62.8) | 0.407 | 24.82 |

A tiny WebP file, no larger than the memory, wins by a wide margin. No style changes that AGVM is not compression.

### At equal strength: a comparison that misleads

This run was added after the test, as description.

| Method | Named | vs `remove` | Bytes |
|---|---|---|---|
| `remove` | 31.0% | | 3509 |
| `soften` | 44.0% | +13.0 (+11.2 to +14.8) | 5612 |
| `soften`, four times slower | 56.3% | +25.3 (+22.4 to +28.1) | 7769 |
| `fade` | 39.5% | +8.5 (+7.1 to +9.7) | 5618 |
| `desaturate` | 40.7% | +9.7 (+7.7 to +11.6) | 5507 |
| `simplify` | 40.8% | +9.8 (+8.2 to +11.2) | 5226 |
| `progressive` | 38.2% | +7.2 (+5.9 to +8.5) | 5512 |
| `defocus` | 39.8% | +8.8 (+6.2 to +11.4) | 3704 |

At the same "50% forgotten", every gradual style looks better. The reason is that it has forgotten less: worn shapes are still stored, so files are 50% to 120% larger. Only `defocus` keeps the same shapes at nearly the same size.

### Speed

Nine strengths of a `high` memory, mean of 7 photos, best of 5 runs on an Apple M5 Pro. Drawing is at 512 × 512.

| Style | Forgetting | Drawing |
|---|---|---|
| `remove` | 0.84 s | 0.37 s |
| `defocus` | 0.88 s | 0.43 s |
| `soften`, `fade`, `desaturate`, `simplify` | 0.91 s | 0.46 to 0.52 s |
| `progressive` | 0.91 s | 0.58 s |

## Why the measures disagree

The viewers prefer `defocus`, LPIPS prefers `remove`, SSIM hardly sees a difference, and PSNR is equal by design. This analysis was also made after the test.

| Measure | Agrees with the viewers when one method forgets more or less | Agrees when methods are compared at the same error |
|---|---|---|
| LPIPS | +0.66 | **−0.56** |
| SSIM | +0.69 | **−0.33** |
| PSNR | +0.70 | held equal |

(Correlation with the subject being named, photo by photo.)

All measures agree that less forgetting is better. Between *kinds* of damage, LPIPS and SSIM rank methods the opposite way from the viewers.

- **Sharpness.** With the same shapes at the same strength, defocus lowers the strength of edges from 16% to 13% of the photo's. LPIPS prefers the sharp version in 84% of 756 pairs. The viewers prefer the blurred one in 19%, the sharp one in 6%, and are undecided in the rest. This fits the idea that LPIPS rewards crisp edges even when they are in the wrong place, while those edges mislead the viewers. We have not tested that idea directly.
- **Equal error is not equal damage.** At equal error, *random* removal beats removal by importance by 25 points. The likely reason: it loses a big shape early, which costs a lot of error, so it reaches the target with three times as many shapes left. At equal size it is 16 points worse. Results at equal error alone can therefore mislead, which is why both are reported.
- **Models may dislike flat shapes as such.** A lightly blurred memory is named more often (99%) than the untouched memory (88%). Part of the gain may come from hiding a style that the models rarely saw in training. People may not have that problem.

So neither result settles which style looks or works better for people.

## Limits

- **No people.** Both viewers are image-text models trained on web photos. They may share the same blind spots.
- Descriptions were written by an AI assistant from the original photos, before any result. Picking one of 84 is easier than naming freely.
- One encoder, one detail level (`high`), photos 480 pixels wide or tall. Averages hide differences between levels: `defocus` helps most between 30% and 60% and not at all from 80%.
- Only the six planned comparisons are corrected for multiple testing. The interval for `soften` just excludes zero, but it is one of many.
- Blurred and downsampled pictures have no file size here, because they are not stored as shapes. A blur of the memory could be stored as the memory plus one number, but it would be as large as the full memory.
- Softer forgetting resembles known ideas, such as the finding that blur helps people recognize blocky portraits. See [related work](RELATED_WORK.md).

**What this does not say.** Nothing here is evidence about human memory. That fading or blurred shapes resemble the way people forget is at most a metaphor. We have not tested it and do not claim it.

## Reproduce

```bash
pip install -e ".[dev]" torch open_clip_torch lpips transformers   # model weights are downloaded too
python benchmarks/degradation.py report test       # tables from the stored results, no models needed
python benchmarks/degradation.py report percent
python benchmarks/degradation.py disagree
python benchmarks/degradation.py test              # the whole test again
```

Photos: 84 CC0 pictures from Wikimedia Commons, 12 of each kind. [`photos.json`](../benchmarks/photos/photos.json) lists author, source and description of each.

**What repeats exactly.** Pictures and strengths of the stored test were made again from a clean installation for three photos: at equal error, every PSNR was the same. File sizes in the stored results can be up to 6 bytes off, because forgotten memories contained one or two random ids at the time. Ids are now counted instead, so new runs give the same bytes every time, apart from time stamps. Sizes are also about 5 bytes smaller than in the stored results, which we left as they are. Other processors or library versions may place a few shapes differently.
