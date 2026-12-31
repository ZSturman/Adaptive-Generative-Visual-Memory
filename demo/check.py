"""Drive the demo in real browser engines, desktop and phone sized.

    pip install playwright && playwright install firefox webkit    # plus Google Chrome
    python demo/build.py && python demo/check.py                   # or: check.py --url https://...
    python demo/check.py iphone --shots DIR

Not part of the test suite, because it needs browsers and the network (Pyodide).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import json
import re
import sys
import threading
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CAT = HERE.parent / "docs/images/source/cat.jpg"
SETUPS = ("chrome", "firefox", "webkit", "iphone", "android")
READY = """() => { const w = document.getElementById('way').value, l = document.getElementById('left').value;
  return current && !working && current.ways[w] && (!l || current.ways[l]); }"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def open_browser(p, name):
    if name in ("chrome", "android"):
        b = p.chromium.launch(channel="chrome")
    else:
        b = getattr(p, "firefox" if name == "firefox" else "webkit").launch()
    size = {"iphone": "iPhone 15", "android": "Pixel 7"}.get(name)
    return b, b.new_context(**(p.devices[size] if size else {"viewport": {"width": 1100, "height": 900}}))


def camera_files():
    """An upright photo, blue above and red below, as phones store it (turned, with a note), and as SVG."""
    turned = Image.new("RGB", (4032, 3024), (30, 80, 230))
    turned.paste((230, 40, 30), (2016, 0, 4032, 3024))      # right half when stored = bottom when shown
    exif, out = Image.Exif(), io.BytesIO()
    exif[274] = 6                                           # turn clockwise to show
    turned.save(out, "JPEG", exif=exif)
    svg = b'''<svg xmlns="http://www.w3.org/2000/svg" width="300" height="400"><rect width="300" height="400"
        fill="rgb(30,80,230)"/><rect y="200" width="300" height="200" fill="rgb(230,40,30)"/></svg>'''
    return [("IMG_0001.JPG", "image/jpeg", out.getvalue()), ("drawing.svg", "image/svg+xml", svg)]


def check(p, name, url, shots):
    browser, context = open_browser(p, name)
    page, errors, hosts = context.new_page(), [], set()
    page.set_default_timeout(120_000)
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.on("pageerror", lambda e: errors.append(f"uncaught: {e}"))
    page.on("request", lambda r: hosts.add((r.method, r.url.split("/")[2])) if "//" in r.url else None)
    phone = name in ("iphone", "android")

    def ready():
        page.wait_for_function(READY, timeout=300_000)

    def text(where):
        return page.inner_text(where)

    def pixels(where):
        return page.evaluate("i => document.getElementById(i).toDataURL()", where)

    def small(where):
        """A 16 x 16 copy, to compare pictures that were compressed separately."""
        return page.evaluate("""i => { const c = document.createElement('canvas'), g = c.getContext('2d');
            c.width = c.height = 16; g.drawImage(document.getElementById(i), 0, 0, 16, 16);
            return [...g.getImageData(0, 0, 16, 16).data]; }""", where)

    def slide(v):
        page.evaluate("""v => { const e = document.getElementById('slider'); e.value = v;
                         e.dispatchEvent(new Event('input')); }""", v)

    def after(act):
        """Run something that starts Python work and return the final status line."""
        act()
        page.wait_for_function("working")
        page.wait_for_function("!working", timeout=300_000)
        ready()
        return text("#status")

    page.goto(url)
    page.wait_for_function("typeof current !== 'undefined' && current")
    ways = page.eval_on_selector_all("#way option", "o => o.map(x => x.value)")
    assert ways == ["remove", "soften", "fade", "desaturate", "simplify", "progressive", "defocus"], ways

    # Every way: loads, differs from removal halfway, agrees at both ends, and compares with the original.
    slide(12)
    plain, seen = pixels("memory"), {}
    for w in ways:
        page.select_option("#way", w)
        ready()
        slide(12)
        seen[w] = pixels("memory")
        assert w == "remove" or seen[w] != plain, f"{w} looks like removal"
        slide(0)
        full = small("memory")
        slide(24)
        end = small("memory")
        if w == "remove":
            first, last, original = full, end, pixels("source")
        assert pixels("source") == original, w
        assert max(abs(a - b) for a, b in zip(full + end, first + last)) <= 8, f"{w}: the ends differ"
    assert len(set(seen.values())) == len(ways)

    # Side by side: same strength, then same error.
    page.select_option("#way", "defocus")
    slide(10)
    for w in ways:
        page.select_option("#left", w)
        ready()
        assert page.evaluate("w => current.ways[w].states[10].frame >= 0", w)
        page.check("#match")
        gap = page.evaluate("""w => {
            const goal = state().psnr, all = current.ways[w].states.map(s => s.psnr),
            shown = +document.getElementById('srcinfo').textContent.match(/([\\d.]+) dB/)[1];
            return [Math.abs(shown - goal), Math.min(...all.map(x => Math.abs(x - goal)))]; }""", w)
        assert abs(gap[0] - gap[1]) < 0.051, (w, gap)
        page.uncheck("#match")
    if shots:
        page.select_option("#left", "remove")
        page.check("#match")
        page.evaluate("scrollTo(0, 0)")
        page.screenshot(path=f"{shots}/{name}.png", full_page=True)
        page.uncheck("#match")
    page.select_option("#left", "")

    # A slow connection and an impatient visitor: the old picture stays, the last choice wins.
    page.click("#examples button:nth-of-type(2)")
    page.wait_for_function("current.name === 'Cat'")
    ready()
    slide(12)
    page.route(re.compile(r"examples/.*\.webp"), lambda r: (time.sleep(0.25), r.continue_()))
    before = pixels("memory")
    page.evaluate("""() => { const s = document.getElementById('way');
        for (const w of ['fade', 'soften', 'simplify']) {
            s.value = w; s.dispatchEvent(new Event('change')); } }""")
    assert pixels("memory") == before, "the picture vanished while loading"
    slide(14)
    slide(12)
    ready()
    page.wait_for_function("document.getElementById('wayinfo').textContent.includes('round off')")
    right = page.evaluate("""() => { const w = current.ways.simplify, c = document.createElement('canvas');
        c.width = current.w; c.height = current.h;
        c.getContext('2d').drawImage(w.frames[w.states[12].frame], 0, 0); return c.toDataURL(); }""")
    assert pixels("memory") == right, "not the last choice"
    page.unroute(re.compile(r"examples/.*\.webp"))

    # A file that does not load: a message, and back to something that can be shown.
    page.route("**/cat.desaturate.webp", lambda r: r.abort())
    known = len(errors)
    page.select_option("#way", "desaturate")
    page.wait_for_function("document.getElementById('status').classList.contains('bad')")
    assert page.input_value("#way") in page.evaluate("Object.keys(current.ways)")
    slide(3)
    slide(12)
    del errors[known:]                  # the browser reports the failed file itself
    page.unroute("**/cat.desaturate.webp")
    page.select_option("#way", "desaturate")
    ready()
    page.select_option("#way", "remove")
    ready()

    # Phones drop graphics memory, and all canvases with it. The pictures must come back by themselves.
    if name in ("chrome", "android"):
        slide(12)
        time.sleep(0.5)
        browser.new_browser_cdp_session().send("Browser.crashGpuProcess")
        time.sleep(4)
        for where in ("#memory", "#source", "#strip"):
            colors = Image.open(io.BytesIO(page.locator(where).screenshot())).convert("RGB").resize((32, 32))
            assert len(colors.getcolors(1024)) > 100, f"{where} is blank after the graphics process stopped"

    # Labels: strengths only take parts away.
    counts = []
    for v in (0, 12, 20):
        slide(v)
        notes = page.locator("#labels li small").all_inner_texts()
        counts.append([int((re.match(r"\d+", s) or ["0"])[0]) for s in notes])
    assert all(a >= b for x, y in zip(counts, counts[1:]) for a, b in zip(x, y)), counts

    # Selecting, labeling, editing and removing, all through Python.
    slide(6)
    page.evaluate("scrollTo(0, 0)")
    page.locator("#overlay").scroll_into_view_if_needed()
    box = page.locator("#overlay").bounding_box()
    spot = {"x": box["width"] * 0.45, "y": box["height"] * 0.35}
    if phone:
        page.locator("#overlay").tap(position=spot)
        assert text("#picked").startswith("One "), text("#picked")
    else:
        page.mouse.move(box["x"] + box["width"] * 0.2, box["y"] + box["height"] * 0.15)
        page.mouse.down()
        page.mouse.move(box["x"] + spot["x"], box["y"] + spot["y"])
        page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.5)
        page.mouse.up()
        assert "parts selected" in text("#picked"), text("#picked")
    labels = page.locator("#labels li").count()
    page.fill("#name", "my label")
    t0 = time.time()
    assert "Labeled" in after(lambda: page.click("#addlabel"))
    first_python = time.time() - t0
    assert page.locator("#labels li").count() == labels + 1
    page.evaluate("pick([current.parts.filter(p => p.type === 'ellipse')[0].id])")
    node = json.loads(page.input_value("#node"))
    old = pixels("memory")

    def edit(params):
        page.fill("#node", json.dumps({"params": params}) if isinstance(params, dict) else params)
        return after(lambda: page.click("#apply"))
    assert edit({**node["params"], "color": [0, 1, 0]}) == "Changed." and pixels("memory") != old
    for bad in ({}, {**node["params"], "radii": ["wide", 1]}, {**node["params"], "color": [1]},
                '{"params": {"center": [0, 0], "radii": [1e999, 1], "color": [1, 0, 0]}}'):
        now = pixels("memory")
        assert "cannot be drawn" in edit(bad) and pixels("memory") == now, bad
    page.fill("#node", "{")
    page.click("#apply")
    assert "not valid JSON" in text("#status")
    parts = page.evaluate("current.parts.length")
    page.evaluate("pick([current.parts.filter(p => p.type === 'ellipse')[0].id])")
    after(lambda: page.click("#remove"))
    assert page.evaluate("current.parts.length") < parts

    # Own picture, with every way computed in the browser.
    t0 = time.time()
    after(lambda: page.set_input_files("#file", str(CAT)))
    upload, spent = time.time() - t0, []
    for w in ways[1:]:
        t0 = time.time()
        after(lambda: page.select_option("#way", w))
        spent.append(time.time() - t0)
    after_all = page.evaluate("Object.keys(current.ways).length")
    assert after_all == len(ways), after_all
    # A camera photo: 12 megapixels, stored sideways. And a format that only the browser may know.
    for name_, mime, data in camera_files():
        after(lambda f={"name": name_, "mimeType": mime, "buffer": data}: page.set_input_files("#file", f))
        assert text("#status").startswith("Drag"), (name_, text("#status"))
        w, h, sky, ground = page.evaluate("""() => { const c = document.getElementById('source');
            const at = y => [...c.getContext('2d').getImageData(c.width / 2, y * c.height, 1, 1).data];
            return [c.width, c.height, at(0.1), at(0.9)]; }""")
        assert h > w and h <= 640 and sky[2] > 180 > sky[0] and ground[0] > 180 > ground[2], \
            (name_, w, h, sky, ground)
    if phone:
        sizes = page.eval_on_selector_all("select, input[type=text], textarea",
                                          "l => l.map(e => parseFloat(getComputedStyle(e).fontSize))")
        assert min(sizes) >= 16, f"iOS would zoom the page: {sizes}"
    after(lambda: page.set_input_files("#file", {"name": "x.png", "mimeType": "image/png", "buffer": b"no"}))
    assert "could not be read" in text("#status")
    slide(5)

    assert not page.evaluate("document.documentElement.scrollWidth > innerWidth"), "the page scrolls sideways"
    assert not errors, errors
    assert {m for m, _ in hosts} == {"GET"} and len({h for _, h in hosts}) <= 2, hosts
    print(f"ok    {name:8} {browser.version:16} first label {first_python:.0f} s, upload {upload:.0f} s, "
          f"another way {max(spent):.0f} s at most; hosts {sorted({h for _, h in hosts})}", flush=True)
    browser.close()


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("setups", nargs="*", default=SETUPS, help=" ".join(SETUPS))
    a.add_argument("--url")
    a.add_argument("--shots", help="folder for screenshots")
    a = a.parse_args()
    if not a.url:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
            Quiet, directory=str(HERE / "dist")))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        a.url = f"http://127.0.0.1:{server.server_port}/"
    failed = 0
    with sync_playwright() as p:
        for name in a.setups:
            try:
                check(p, name, a.url, a.shots)
            except Exception as exc:
                failed += 1
                print(f"FAIL  {name}: {type(exc).__name__}: {str(exc)[:500]}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
