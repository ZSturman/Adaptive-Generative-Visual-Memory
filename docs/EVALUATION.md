# Does meaning survive forgetting?

Two parts: an automatic test that has been run, and a small study with people that has only been planned.

## What we want to know

1. How far can a picture be forgotten before its subject is lost?
2. Does the order of forgetting matter, or only the amount?
3. Does it depend on detail level and on the kind of picture?
4. Does naming a part help it last?

## Criteria

These were written down before the results were seen.

- **Survives.** At a given strength, viewers name the subject at least half as often as for the untouched photo, and the lower end of the 95% interval is above chance.
- **Half-life.** The strength at which naming falls to half its rate on untouched photos. A higher half-life means meaning lasts longer.
- **Better order.** One order beats another only if the 95% interval of the difference, resampled over pictures, excludes zero.
- **Better than blur.** Shapes are worth something beyond low resolution only if they beat the original photo blurred to the same PSNR.

## Part 1: automatic test

A CLIP ViT-B/32 model plays the viewer. For each forgotten picture it picks one of 28 short descriptions (*caption*) and one of the 28 original photos (*identity*). Chance is 4%. Code: [`benchmarks/semantics.py`](../benchmarks/semantics.py).

### Results

On the untouched photos the caption was right 96% of the time.

| detail | strategy | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 80% | 100% | half-life (95% interval) | survives up to |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| high | error | 93% | 93% | 86% | 82% | 46% | 32% | 32% | 14% | 7% | 0.40 (0.35 to 0.51) | 30% |
| high | structure | 93% | 93% | 82% | 61% | 46% | 36% | 25% | 21% | 7% | 0.39 (0.28 to 0.53) | 30% |
| high | saliency | 93% | 89% | 86% | 64% | 61% | 36% | 36% | 14% | 7% | 0.45 (0.30 to 0.61) | 40% |
| high | area | 93% | 86% | 79% | 61% | 39% | 25% | 11% | 7% | 7% | 0.36 (0.28 to 0.44) | 30% |
| high | random | 93% | 75% | 50% | 14% | 18% | 7% | 4% | 4% | 7% | 0.21 (0.15 to 0.24) | 20% |
| high | blur, same PSNR | 96% | 100% | 100% | 100% | 96% | 93% | 64% | 29% | 4% | 0.65 (0.60 to 0.70) | 60% |
| high | error, middle labeled | 93% | 89% | 93% | 71% | 50% | 50% | 21% | 14% | 7% | 0.51 (0.34 to 0.55) | 50% |
| medium | error | 86% | 75% | 64% | 50% | 25% | 18% | 21% | 14% | 7% | 0.31 (0.18 to 0.37) | 30% |
| medium | structure | 86% | 68% | 64% | 39% | 29% | 25% | 25% | 18% | 7% | 0.26 (0.10 to 0.35) | 20% |
| medium | saliency | 86% | 75% | 54% | 43% | 32% | 14% | 25% | 18% | 7% | 0.25 (0.15 to 0.40) | 20% |
| medium | area | 86% | 64% | 46% | 32% | 25% | 21% | 18% | 11% | 7% | 0.19 (0.10 to 0.30) | 10% |
| medium | random | 86% | 54% | 29% | 21% | 11% | 21% | 4% | 11% | 7% | 0.12 (0.07 to 0.18) | 10% |
| low | error | 43% | 43% | 43% | 32% | 25% | 21% | 21% | 7% | 7% | 0.00 (0.00 to 0.30) | never |
| sketch | error | 29% | 29% | 25% | 29% | 21% | 18% | 11% | 7% | 7% | 0.00 (0.00 to 0.00) | never |

**1. How far?** A `high` memory keeps its subject to about 30% strength and is at half its rate by 40%. A `medium` memory loses it about a tenth sooner. `low` and `sketch` memories do not pass even before forgetting starts: they are abstractions from the outset.

**2. Does the order matter?** Yes against naive orders, no among the informed ones. Averaged over strengths 10% to 90%, compared with `error`:

| strategy | caption hits | identity hits |
|---|---|---|
| structure | -1.6 points (-5.6 to +2.4) | -2.8 points (-6.3 to +1.6) |
| saliency | +0.4 points (-4.0 to +4.4) | +0.8 points (-2.0 to +3.6) |
| area | -9.5 points (-15.9 to -3.2) | -10.7 points (-16.3 to -4.8) |
| random | -25.4 points (-32.5 to -18.7) | -18.3 points (-25.0 to -11.1) |
| blur, same PSNR | +23.0 points (+13.9 to +32.1) | +24.6 points (+16.3 to +32.9) |
| error, middle labeled | -1.2 points (-5.2 to +2.8) | +1.6 points (-2.8 to +6.0) |

**3. Shapes against blur.** This is the clearest result, and it goes against AGVM. The same photo, blurred to the same PSNR, stays recognizable much longer (half-life 0.65 against 0.40). Blur keeps soft outlines in the right place, while a few hard-edged shapes suggest wrong ones. The comparison is not about size, since the blurred photo is not stored as a small program, but it shows that forgetting by shapes is a look and not an efficient way to keep meaning.

**4. Kind of picture** (`high`, `error`):

| kind | photos | untouched | 0% | 10% | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|---|---|---|---|
| people | 7 | 100% | 100% | 86% | 86% | 71% | 57% | 14% | 14% |
| things | 7 | 100% | 100% | 100% | 100% | 100% | 71% | 71% | 43% |
| buildings | 8 | 100% | 88% | 88% | 75% | 75% | 25% | 12% | 38% |
| water | 6 | 83% | 83% | 100% | 83% | 83% | 33% | 33% | 33% |

People seem to go first and single objects last, but the groups are small.

**5. Labels.** We labeled the shapes in the middle half of the frame:

|  | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 80% |
|---|---|---|---|---|---|---|---|---|
| labeled parts left, without label | 100% | 72% | 50% | 34% | 20% | 11% | 5% | 0% |
| labeled parts left, with label | 100% | 85% | 73% | 57% | 39% | 23% | 12% | 2% |
| PSNR of the middle, without label | 24.0 | 22.8 | 22.2 | 21.6 | 20.9 | 20.1 | 19.2 | 16.9 |
| PSNR of the middle, with label | 24.0 | 23.1 | 22.7 | 22.2 | 21.5 | 20.7 | 19.6 | 16.8 |
| PSNR of the whole, without label | 24.8 | 23.6 | 23.0 | 22.4 | 21.7 | 21.0 | 20.1 | 17.7 |
| PSNR of the whole, with label | 24.8 | 23.5 | 22.9 | 22.2 | 21.4 | 20.6 | 19.6 | 17.1 |

Labels do what they promise: about twice as many of the named parts are left at 40% and 50%, and the middle is up to 0.6 dB better, at the expense of the rest. They did not make the subject easier to recognize (last row of the comparison above).

### Limits

- CLIP is not a person. It was trained on photos, so flat shapes may confuse it more, or less, than they confuse us.
- 28 photos give wide intervals, and groups of six to eight can only hint.
- The 28 descriptions were written by an AI assistant from the original photos, one per photo.
- Choosing among 28 options is easier than naming a picture unaided.

## Part 1b: other ways to forget

A second automatic test, on 84 new photos and with a second viewer model, compares seven ways of forgetting with each other and with plain blur. It has its own page: [DEGRADATION.md](DEGRADATION.md).

## Part 2: a small study with people (ready, not yet run)

Everything needed is in [`study/`](../study/README.md): a page that shows the pictures, a rating sheet, the analysis, and a [checklist](../study/CHECKLIST.md). This section is the plan. It was changed in December 2026, before anyone had taken part, to include the ways of forgetting tested in Part 1b.

**Purpose.** To see whether people agree with the automatic test. It is exploratory. It cannot show anything about human memory, because nobody is asked to remember.

**Participants.** 16 adults with normal or corrected vision who have not seen the pictures. Unpaid volunteers are enough.

**Pictures.** 24 of the held-out CC0 photos, four each of people, animals, buildings, vehicles, food and objects, without famous places. All are encoded at `high`.

**Conditions.** Each person sees each picture in one condition only, rotated so that every picture appears equally often in every condition:

| Condition | Compared with `remove`, it asks |
|---|---|
| `remove`, the default | – |
| `defocus` | Does losing focus help people as it helps the models? |
| `progressive` | Does wearing shapes down gradually help? The models say no |
| The full memory, blurred | Is plain blur better for people too? |

Nine levels per picture, from most forgotten to least, have the same PSNR in all four conditions.

**Procedure** (about 20 minutes, on a computer or tablet)

1. Consent, then two practice pictures.
2. A picture starts at its most forgotten level and becomes clearer every 3 seconds. The person presses a key when they think they know what it shows, types it, and says how sure they are from 1 to 5.
3. The picture is hidden while they type. Then the sequence goes on, whether the answer was right or not, and nothing says which. They may change their answer.
4. At the end they see the original and say what it shows. This gives the ceiling.

Going from forgotten to clear matters. In the other direction, people would already know the answer.

**Scoring.** Two raters who cannot see the condition mark each answer 2 (names the subject), 1 (only the scene, or something related) or 0. The report gives their agreement (Cohen's kappa). They settle differences by talking.

**Main result.** The level at which the subject is first named and not changed to something wrong afterwards. `defocus`, `progressive` and blur are each compared with `remove`: mean difference with a 95% interval, resampling both people and pictures. No other comparison counts as a finding.

**How small a difference can it show?** With made-up participants, 16 people detect a true difference of 12 points of strength 95% of the time, 8 points about half the time, and 5 points 10% of the time. **A result of "no difference" would therefore only rule out large ones.** The made-up spread between people and pictures is a guess, so the real figures will differ.

**What the results would mean**

| Result | Next step |
|---|---|
| `defocus` is better than `remove` | Apply the rule below |
| `defocus` is not better, though the models say so | The models misjudge hard edges. Stop using them to choose between styles |
| `progressive` is not better than `remove` | Keep it as an effect only |
| Blur is better than `remove` | Confirms that shapes are a style and not a better way to forget |
| People and models rank the pictures alike (Spearman above 0.6) | Keep using the automatic test between studies |

### When would `defocus` become the default?

`remove` stays the default, and `defocus` stays marked as experimental, unless **all** of these hold. The rule was written before anyone took part.

1. 16 complete participants, kappa of at least 0.6, and the originals named at least 90% of the time.
2. The 95% interval of `defocus` − `remove` lies entirely above zero, and the difference is at least 5 points.
3. `defocus` is not worse by more than 5 points on average for any of the six kinds of picture.
4. The study matches methods at equal error only. At equal file size, the automatic test must still favor `defocus`.

If only some hold, `defocus` stays an option and the result is published as it is. A change of default would come in a new minor version, with the old look still available as `--style remove`.

**Care for participants.** The page collects no names, contact details or IP addresses, and sends nothing. It says plainly that this is a test of software and not of anyone's memory. Anyone may stop at any time and have their answers deleted. If the work is done at or for an institution, ask its ethics board first.
