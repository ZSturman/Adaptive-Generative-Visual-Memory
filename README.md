# Adaptive Generative Visual Memory

AGVM turns a picture into a small, readable program of shapes. You can draw that program again at any size, look inside it, label parts of it, and let it **forget**: detail goes first, broad color and layout go last.

![A cup of coffee fading from a few hundred shapes to one color](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/forgetting.gif)

```bash
agvm forget photo.jpg -o photo.gif
```

> **Status: alpha.** This is a research and creative-coding project. It is not an image compressor and not a model of human memory. See [limitations](#limitations).

## Install

Python 3.10 or newer. The only dependencies are NumPy and Pillow.

```bash
git clone https://github.com/ZSturman/Adaptive-Generative-Visual-Memory
cd Adaptive-Generative-Visual-Memory
python -m venv .venv && source .venv/bin/activate
pip install -e .
agvm validate          # encodes the 12 bundled samples and prints a report
```

The package is not on PyPI yet.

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

More in [`examples/`](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/examples). There is also a [browser demo prototype](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/demo) you can run locally, with upload and a forgetting slider.

## What you get

**Detail levels.** `sketch`, `low`, `medium`, `high` and `ultra` set how many shapes may be used (24 to 900). `--shapes N` sets an exact budget and `--kinds triangle` limits the vocabulary.

![Three photos at five detail levels](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/detail.jpg)

**Forgetting.** Each shape is ranked by how much of the picture it restores for its cost. Forgetting removes shapes from the bottom of that ranking, and the shapes that stay shift color to stand in for what was lost. Only the memory is needed, not the original picture.

![Three photos being forgotten](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/forgetting.jpg)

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
| AGVM `medium` | 154 | 5.4 KB | 23.3 dB | 82% |
| AGVM `high` | 374 | 11.9 KB | 24.7 dB | 96% |
| [`primitive`](https://github.com/fogleman/primitive), as many shapes as `medium` | 152 | 5.1 KB | 23.2 dB | 89% |
| WebP, no larger than `medium` | – | 4.8 KB | 29.0 dB | 100% |
| AGVM 0.1 | – | 1.2 KB | 18.1 dB | 11% |

\* How often a CLIP model picks the right original out of the 28 from the rendering alone.

![Original, version 0.1, and version 0.2 at two detail levels](https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/before-after.jpg)

## Limitations

- **It is not compression.** A WebP file of the same size looks far better.
- **The subject fades before the layout does.** At one third strength recognition of a `medium` memory drops from 82% to 29%. After that, mostly color and composition remain. Start from `high` if you want the subject to last longer.
- **"Importance" means pixels restored.** We also tried contrast, structure and saliency rankings. On average they did no better, so the simplest is the default. Nothing here knows what a face is.
- **Faces, text and fine texture** need many shapes and are the first things to go.
- **Speed.** On an Apple M5 Pro, `medium` takes about 6 seconds per picture, `high` 21 and `ultra` 90. Rendering and forgetting are quick.
- **Color + depth support is experimental**: it makes flat layers at fixed depths, not a 3D reconstruction.
- The file format may change before 1.0. Files from 0.1 still load.

## How it compares

Drawing pictures with shapes is well-trodden ground, and `primitive` does it as well as AGVM. What AGVM adds is what happens afterwards: an inspectable program with a fixed order of forgetting, colors that adapt as shapes disappear, and names that outlive the evidence. [Related work](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/RELATED_WORK.md) covers this in detail.

## Documentation

- [Architecture and file format](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/ARCHITECTURE.md)
- [Benchmarks](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/BENCHMARKS.md)
- [Related work](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/RELATED_WORK.md)
- [Changelog](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/CHANGELOG.md) and [next steps](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/blob/main/docs/NEXT_STEPS.md)

## Development

```bash
pip install -e ".[dev]"
pytest                 # about a minute
ruff check .
python scripts/build_docs_images.py     # regenerate the pictures above
```

## License and credits

MIT. Example photos come from the [scikit-image](https://scikit-image.org) collection: *astronaut* (NASA, public domain), *coffee* and *cat* (CC0). The benchmarks also use the [Kodak image suite](https://r0k.us/graphics/kodak/), which is downloaded on demand and not redistributed here.
