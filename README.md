# Adaptive Generative Visual Memory

AGVM turns a picture into a small, readable program of shapes. You can draw that program again at any size, look inside it, label parts of it, and let it **forget**: detail goes first, broad color and layout go last.

![A cup of coffee fading from a few hundred shapes to one color](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/forgetting.gif)

```bash
agvm forget photo.jpg -o photo.gif
```

**[Try it in your browser](https://zsturman.github.io/Adaptive-Generative-Visual-Memory/)**, with your own picture. Nothing is uploaded.

> **Status: alpha.** This is a research and creative-coding project. It is not an image compressor and not a model of human memory. See [limitations](#limitations).

## What it does, and what for

![A photo of a coffee cup, the same photo made of shapes, and two versions with most shapes forgotten](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/how-it-works.jpg)

1. **Encode.** A photo becomes a list of simple shapes, called a *memory*.
2. **Forget.** The shapes that matter least to the picture go first.
3. **Draw.** Whatever is left can be drawn at any size.

Use it to make shape versions and fading animations of photos, to explore how much of a picture can go before you no longer know what it shows, or to build on a picture format that is plain, editable JSON.

**New here?** The [getting started guide](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/GETTING_STARTED.md) goes through it step by step, for iPhone, Android, macOS, Windows and Linux. On a phone, use the [demo](https://zsturman.github.io/Adaptive-Generative-Visual-Memory/).

## Install

Python 3.10 or newer. The only dependencies are NumPy and Pillow. On Windows, the first line is `py -m venv .venv; .venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install agvm            # 0.2.0a1, an alpha
agvm validate               # encodes the 12 bundled samples and prints a report
```

For the development version, install from GitHub instead:

```bash
pip install git+https://github.com/ZSturman/Adaptive-Generative-Visual-Memory
```

## Try it

```bash
agvm encode photo.jpg -o photo.json            # picture -> memory
agvm render photo.json --size 1600x1200        # memory -> picture, any size
agvm decay photo.json --strength 0.5           # a half-forgotten copy
agvm forget photo.json -o photo.png            # the whole fade as one strip
agvm compare photo.jpg photo.json              # MSE, PSNR, SSIM
agvm inspect photo.json                        # draw the node graph
```

```python
from agvm import encode_image, decay_series, render_memory, save_memory

memory = encode_image("photo.jpg", detail="high")
save_memory(memory, "photo.json")                   # or photo.json.gz
for faded in decay_series(memory, [0.25, 0.5, 0.75]):
    pixels = render_memory(faded, (640, 480))       # uint8 array
```

More in [`examples/`](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/examples).

## What you get

**Detail levels.** `sketch`, `low`, `medium`, `high` and `ultra` set how many shapes may be used (24 to 900). `--shapes N` sets an exact budget and `--kinds triangle` limits the vocabulary.

![Three photos at five detail levels](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/detail.jpg)

**Forgetting.** Each shape is ranked by how much of the picture it restores for its cost. Forgetting removes shapes from the bottom of that ranking, and the shapes that stay shift color to stand in for what was lost. Only the memory is needed, not the original picture.

![Three photos being forgotten](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/forgetting.jpg)

**Other ways to forget (experimental).** Shapes can also soften, fade, lose color or go out of focus. `agvm styles` puts them side by side, and the [demo](https://zsturman.github.io/Adaptive-Generative-Visual-Memory/) lets you compare any two at equal error. These are in the development version, so install from GitHub to try them.

```bash
agvm styles photo.jpg -o styles.png             # all styles, one sheet
agvm forget photo.jpg --style defocus -o soft.gif
```

![Three photos with every style at the same error, next to a plain blur](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/styles.jpg)

In a [test on 84 photos](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/DEGRADATION.md), wearing shapes down gradually was no better than removing them. `defocus` helped two vision models name the subject (47% against 31% at equal error), and a plain blur helped more (62%). No people have been tested, so removal stays the default.

**Concepts.** You can name a part of a memory. The named shapes are then forgotten later than they would have been, and the name stays even when nothing of the picture is left.

```bash
agvm update photo.json --node root --concept "Sunday morning" --evidence n12,n15
```

**Plain data.** A memory is a JSON file of nodes such as:

```json
{"id": "n12", "type": "ellipse",
 "params": {"center": [0.12, -0.41], "radii": [0.3, 0.12], "rotate": 0.4, "color": [0.8, 0.2, 0.1], "alpha": 0.8}}
```

## How good is it?

Averages over 28 public photos ([full method and tables](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/BENCHMARKS.md)):

| | parts | size (gzip) | PSNR | recognized* |
|---|---|---|---|---|
| AGVM `low` | 63 | 2.7 KB | 21.9 dB | 36% |
| AGVM `medium` | 155 | 5.5 KB | 23.3 dB | 75% |
| AGVM `high` | 376 | 11.9 KB | 24.8 dB | 96% |
| [`primitive`](https://github.com/fogleman/primitive), as many shapes as `medium` | 152 | 5.1 KB | 23.2 dB | 89% |
| WebP, no larger than `medium` | – | 4.9 KB | 29.0 dB | 100% |
| AGVM 0.1 | – | 1.2 KB | 18.1 dB | 11% |

\* How often a CLIP model picks the right original out of the 28 from the rendering alone.

![Original, version 0.1, and version 0.2 at two detail levels](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/before-after.jpg)

## Limitations

- **It is not compression.** A WebP file of the same size looks far better.
- **The subject fades before the layout does.** In an [automatic test](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/EVALUATION.md), the subject of a `high` memory could still be named up to about 30% strength, and rarely beyond 50%. A plain blur of equal error keeps it recognizable for longer, also compared with every experimental style, so forgetting by shapes is a style and not the best way to keep meaning.
- **"Importance" means pixels restored.** We also tried contrast, structure and saliency rankings. On average they did no better, so the simplest is the default. Nothing here knows what a face is.
- **Faces, text and fine texture** need many shapes and are the first things to go.
- **Speed.** On an Apple M5 Pro, `medium` takes about 2 seconds per picture, `high` 4 and `ultra` 12. Rendering and forgetting are quicker.
- **Color + depth support is experimental**: it makes flat layers at fixed depths, not a 3D reconstruction.
- The file format may change before 1.0. Files from 0.1 still load.

## How it compares

Established techniques do most of the work here. [`primitive`](https://github.com/fogleman/primitive) draws pictures with shapes as well as AGVM does, and others have ranked and removed shapes before.

AGVM's own part is an experiment built on top: forgetting that needs only the saved file, colors that adapt as shapes disappear, and names that a person can attach and that outlive the picture. "Memory" and "forgetting" are metaphors. Nothing here models how people remember. [Related work](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/RELATED_WORK.md) gives credit in detail.

## Documentation

- [Getting started](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/GETTING_STARTED.md)
- [Architecture and file format](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/ARCHITECTURE.md)
- [Benchmarks](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/BENCHMARKS.md)
- [Does meaning survive forgetting? Tests and a study plan](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/EVALUATION.md)
- [Do gentler ways of forgetting help? Test and results](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/DEGRADATION.md)
- [Related work](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/RELATED_WORK.md)
- [Changelog](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/CHANGELOG.md) and [next steps](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/NEXT_STEPS.md)

## Development

```bash
git clone https://github.com/ZSturman/Adaptive-Generative-Visual-Memory
cd Adaptive-Generative-Visual-Memory
pip install -e ".[dev]"
pytest                 # one to two minutes
ruff check .
python scripts/build_docs_images.py     # regenerate the pictures above
```

## License and credits

MIT. Example photos come from the [scikit-image](https://scikit-image.org) collection: *astronaut* (NASA, public domain), *coffee* and *cat* (CC0). The benchmarks also use the [Kodak image suite](https://r0k.us/graphics/kodak/), which is downloaded on demand and not redistributed here, and 84 CC0 photos from Wikimedia Commons ([list](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/benchmarks/photos/photos.json)).
