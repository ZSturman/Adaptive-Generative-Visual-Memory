# Browser demo

**[Open the demo](https://zsturman.github.io/Adaptive-Generative-Visual-Memory/)**

Drag a slider to forget a picture, choose how it is forgotten, compare two ways at equal strength or equal error, look at the shapes it is made of, edit or remove them, and name parts to see how long they last. Everything runs in the browser, so pictures are not uploaded.

![The demo comparing removal with loss of focus at equal error](../docs/images/demo.png)

## Run it yourself

```bash
pip install -e ".[dev]"
python demo/build.py
python -m http.server -d demo/dist 8000     # open http://localhost:8000
```

`build.py` writes a static folder: the page, the wheel, and three examples encoded in advance. There is no server code, account, paid service or tracking.

## How it works

- **Examples** need no computation: the 25 stages of each style are stored as pictures and loaded when chosen, along with the memory and its labels.
- **Uploads, edits and new labels** run the real `agvm` package through [Pyodide](https://pyodide.org). The first use downloads about 10 MB from the jsDelivr CDN, which therefore sees the visitor's IP address but never the picture.
- **Labels** in the examples were drawn by hand (see `LABELS` in `build.py`). AGVM does not recognize objects.
- Uploads are reduced to 640 pixels first. Very large photos, and formats that only the browser knows (such as HEIC in Safari), are converted in the browser before that.

## Tested with

[`check.py`](check.py) drives the page in Chrome 159, Firefox 162 and WebKit 27.2, the engine of Safari, and in emulated iPhone 15 and Pixel 7 layouts. It tries every style, both kinds of comparison, quick switching on a slow connection, a failed download, selecting, labeling, invalid edits, removing, uploading and a broken file. All five passed in December 2026. An upload took 8 to 13 seconds on a fast laptop, and another style of it up to 9. Results on real phones are in the [checklist](DEVICE_CHECKLIST.md).

```bash
pip install playwright && playwright install firefox webkit    # and Google Chrome
python demo/build.py && python demo/check.py
```

**With real touches on a phone.** Emulated layouts missed that Safari on an iPhone moves a slider only by its handle, so two scripts do the steps of the checklist through the phone's own touch input, on the published page. Both also run on a simulator or emulator, which does not count as a phone test.

```bash
python demo/android.py                      # Android phone on USB, unlocked, USB debugging on

python demo/iphone/fixtures.py              # made pictures for the iPhone and iPad test
cd demo/iphone && xcodegen                  # device on USB, unlocked; needs Xcode and XcodeGen
xcodebuild test -project DemoTouch.xcodeproj -scheme DemoTouch -destination id=DEVICE \
  -derivedDataPath build DEVELOPMENT_TEAM=YOUR_TEAM | grep RESULT
```

The iPhone and iPad test brings its own pictures, takes one camera photo that is not kept, and deletes the files it saves except two small ones named “Astronaut”. `fixtures.py FILE` then opens the files that came back from the device with `agvm`. Do not publish the result bundle: the lists of files and photos in it are private.

## Hosting

GitHub Pages, deployed by [`demo.yml`](../.github/workflows/demo.yml) when `main` changes. Limits checked in December 2026:

| Host | Free plan | Why / why not |
|---|---|---|
| **[GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)** | 1 GB site, soft limit of 100 GB traffic a month | Already where the code is; no extra account. Not meant for commercial services |
| [Hugging Face static Space](https://huggingface.co/docs/hub/spaces-sdks-static) | Free for everyone | Good second home, since people browse demos there |
| [Cloudflare Pages](https://developers.cloudflare.com/pages/platform/limits/) | 500 builds a month, 25 MiB per file | Fine if traffic outgrows GitHub |
| [Netlify](https://docs.netlify.com/manage/accounts-and-billing/billing/billing-for-credit-based-plans/credit-based-pricing-plans/) | 300 credits a month; 1 GB of traffic costs 20 | Runs out soonest |

A first example view is under 1 MB, so 100 GB is roughly 100,000 visits.
