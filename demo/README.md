# Browser demo

**[Open the demo](https://zsturman.github.io/Adaptive-Generative-Visual-Memory/)**

Drag a slider to forget a picture, look at the shapes it is made of, edit or remove them, and name parts to see how long they last. Everything runs in the browser, so pictures are not uploaded.

![The demo with the astronaut example, a quarter forgotten](../docs/images/demo.png)

## Run it yourself

```bash
pip install -e ".[dev]"
python demo/build.py
python -m http.server -d demo/dist 8000     # open http://localhost:8000
```

`build.py` writes a static folder: the page, the wheel, and three examples encoded in advance. There is no server code, account, paid service or tracking.

## How it works

- **Examples** need no computation: the 25 stages are stored as pictures, along with the memory and its labels.
- **Uploads, edits and new labels** run the real `agvm` package through [Pyodide](https://pyodide.org). The first use downloads about 10 MB from the jsDelivr CDN, which therefore sees the visitor's IP address but never the picture.
- **Labels** in the examples were drawn by hand (see `LABELS` in `build.py`). AGVM does not recognize objects.
- Uploads are reduced to 640 pixels first.

## Tested with

The full flow (examples, slider, selecting, labeling, editing, removing, uploading, a broken file) passes in Chrome 159, Firefox 162 and WebKit 27.2, the engine of Safari, and in emulated iPhone 15 and Pixel 7 layouts. An upload took 6 to 10 seconds on a fast laptop. It has not been tried on a physical phone.

## Hosting

GitHub Pages, deployed by [`demo.yml`](../.github/workflows/demo.yml) when `main` changes. Limits checked in December 2026:

| Host | Free plan | Why / why not |
|---|---|---|
| **[GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)** | 1 GB site, soft limit of 100 GB traffic a month | Already where the code is; no extra account. Not meant for commercial services |
| [Hugging Face static Space](https://huggingface.co/docs/hub/spaces-sdks-static) | Free for everyone | Good second home, since people browse demos there |
| [Cloudflare Pages](https://developers.cloudflare.com/pages/platform/limits/) | 500 builds a month, 25 MiB per file | Fine if traffic outgrows GitHub |
| [Netlify](https://docs.netlify.com/manage/accounts-and-billing/billing/billing-for-credit-based-plans/credit-based-pricing-plans/) | 300 credits a month; 1 GB of traffic costs 20 | Runs out soonest |

A first example view is under 1 MB, so 100 GB is roughly 100,000 visits.
