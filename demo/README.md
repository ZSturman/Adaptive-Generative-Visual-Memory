# Browser demo (prototype)

Upload a picture, drag a slider to forget it, and compare it with the original. The real `agvm` package runs in the browser through [Pyodide](https://pyodide.org), so pictures are not uploaded anywhere.

![The demo after uploading a picture, one third forgotten](../docs/images/demo.png)

```bash
pip install -e ".[dev]"
python demo/build.py
python -m http.server -d demo/dist 8000     # open http://localhost:8000
```

`build.py` writes a static folder: the page, the wheel, and three examples encoded in advance. No server code is needed.

## How it works

- The examples show at once. Python (about 10 MB, from the jsDelivr CDN) loads only when someone chooses a picture.
- `worker.js` encodes off the main thread and returns 25 renders, so the slider only swaps images.
- Pictures are reduced to 640 pixels first.

## Before putting it online

- Choose a host. Any static host works, such as GitHub Pages.
- Test Safari, Firefox and a real phone. Only desktop Chrome has been tested.
- Consider hosting Pyodide alongside the page, which removes the third-party request.
- Add a cancel button for slow devices.
