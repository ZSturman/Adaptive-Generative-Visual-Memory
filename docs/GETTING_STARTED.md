# Getting started

## What this is

AGVM redraws a photo as a list of simple shapes: ellipses, triangles, rectangles and soft blobs. That list is called a *memory*. Then it can *forget*: the shapes that matter least to the picture go first, so fine detail disappears early, and broad color and layout stay longest.

![A photo of a coffee cup, the same photo made of shapes, and two versions with most shapes forgotten](images/how-it-works.jpg)

## What it is for

- **Making something.** Turn a photo into a shape version, or into an animation that slowly fades to one color.
- **Exploring a question.** How much of a picture can go before you no longer know what it shows?
- **Building on it.** A memory is plain JSON. You can read it, change a shape, name a part, and draw it again at any size.

It is **not** for making files smaller (a WebP file of the same size looks far better), for repairing photos, or for showing how human memory works.

## Choose where to start

| You have | Start here |
|---|---|
| An iPhone, iPad or Android phone | [The browser demo](#in-the-browser) |
| A computer, and you just want to look | [The browser demo](#in-the-browser) |
| A computer, and you want animations, many pictures, or Python | [Install it](#on-a-computer) |

## In the browser

Open the **[demo](https://zsturman.github.io/Adaptive-Generative-Visual-Memory/)**. There is nothing to install, and your pictures are not uploaded.

1. **Pick a picture.** Start with *Astronaut*, *Cat* or *Coffee*. They are ready at once.
2. **Drag the strip** under the pictures to the right. The original stays on the left, and the memory on the right forgets.
3. **Try your own** with *Choose a picture*. The first time, about 10 MB of Python is loaded. Then expect some seconds to half a minute, depending on your device.
4. **Save** the picture you see, or the memory as a file.

**iPhone and iPad (Safari)**
- *Choose a picture* offers your photo library, the camera and Files. HEIC photos work.
- When you save, Safari asks whether to download. The file is then in the Files app, under *Downloads*. To move a picture to Photos, open it there, press Share, and choose *Save Image*.

**Android (Chrome)**
- *Choose a picture* offers your photos. On an iPhone it also offers the camera; on Android, use *Take a photo*.
- Saved files are in *Downloads*, in the Files app.

**Computer**
- You can also drop a photo anywhere on the page.
- Drag across the right picture to select an area. When the strip is selected, the arrow keys move it.

**Going further.** Select a few shapes, for example a face, give them a name and press *Add label*. Named parts are forgotten later. The menu under the right picture has six other, experimental ways of forgetting.

## On a computer

You need Python 3.10 or newer. Open a terminal and copy the lines for your system.

**macOS** (Terminal app). If `python3 --version` is older than 3.10 or missing, get Python from [python.org](https://www.python.org/downloads/).

```sh
mkdir agvm-test && cd agvm-test
python3 -m venv .venv
source .venv/bin/activate
pip install agvm
```

**Windows** (PowerShell). If `py --version` does not work, get Python from [python.org](https://www.python.org/downloads/).

```powershell
mkdir agvm-test; cd agvm-test
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install agvm
```

If Windows says that running scripts is disabled, leave out the third line and write `.venv\Scripts\python -m pip` instead of `pip`, and `.venv\Scripts\agvm` instead of `agvm`.

**Linux.** On Debian and Ubuntu, `sudo apt install python3-venv` may be needed first.

```sh
mkdir agvm-test && cd agvm-test
python3 -m venv .venv
source .venv/bin/activate
pip install agvm
```

Check that it works. This prints a table with 12 lines:

```sh
agvm validate
```

Later, in a new terminal, go to the folder and run the `activate` line again.

## First example

Get the example photo, or put a photo of your own in the folder and use its name. On Windows, write `curl.exe` instead of `curl`.

```sh
curl -LO https://raw.githubusercontent.com/ZSturman/Adaptive-Generative-Visual-Memory/main/docs/images/source/coffee.jpg
```

**1. Watch it fade.** This takes a few seconds.

```bash
agvm forget coffee.jpg -o coffee.gif
```

Open `coffee.gif`, in a web browser if your picture viewer does not play it:

![The coffee cup fading to one color](images/forgetting.gif)

**2. Do it step by step.** Make a memory, and draw it at any size:

```bash
agvm encode coffee.jpg -o coffee.json
agvm render coffee.json --size 1200x800 -o shapes.png
```

**3. Forget half, and look at what is left:**

```bash
agvm decay coffee.json --strength 0.5 -o half.json
agvm render half.json -o half.png
```

`--strength` goes from 0 (nothing forgotten) to 1 (one color).

**4. Put the whole fade in one picture:**

```bash
agvm forget coffee.json -o strip.png
```

## Change the look

| You want | Add this to `encode`, or to `forget` with a photo |
|---|---|
| Closer to the photo, but slower | `--detail high` (or `ultra`) |
| Rougher and more abstract | `--detail sketch` (or `low`) |

`encode` also takes `--shapes 80` for an exact number of shapes, and `--kinds triangle` for triangles only. `agvm forget --help` lists everything else.

## In Python

```python
from agvm import decay_series, encode_image, render_memory, save_memory

memory = encode_image("coffee.jpg")
save_memory(memory, "coffee.json")
for faded in decay_series(memory, [0.25, 0.5, 0.75]):
    pixels = render_memory(faded, (640, 480))       # a NumPy array, height x width x 3
```

## If something goes wrong

| You see | Do this |
|---|---|
| `command not found: agvm` | Run the `activate` line again, in the folder from the start |
| `externally-managed-environment` | You are outside the virtual environment. Start with the `venv` line |
| `No matching distribution found` | Your Python is older than 3.10. Check with `python --version` |
| `agvm: error: no such file` | The photo is not in this folder. Check its name |
| Warnings about `matmul` on a newer Mac | The result is correct. NumPy reports them by mistake, and the next version hides them |
| The demo page says Python could not start | Reload the page, and check that the browser is up to date. The examples work without Python |

Something else? [Open an issue](https://github.com/ZSturman/Adaptive-Generative-Visual-Memory/issues).
