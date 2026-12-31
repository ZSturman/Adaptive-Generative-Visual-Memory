"""Do the steps of DEVICE_CHECKLIST.md that a script can do, in Chrome on an Android phone or emulator.

    pip install playwright pillow            # no browser download needed
    python demo/android.py                   # phone on USB, unlocked, with USB debugging on

Touches go through Android itself, not through the browser. The script adds a test photo to the phone
and saves two files, and deletes all of them at the end. It takes no screenshots
and does not read other files.
An emulator run is not a phone test: the script says which one it was.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

LIVE = "https://zsturman.github.io/Adaptive-Generative-Visual-Memory/"
CAT = Path(__file__).resolve().parent.parent / "docs/images/source/cat.jpg"
PHOTOS = "/sdcard/Pictures/agvm-test"
results = []


def adb(*args, raw=False):
    out = subprocess.run(["adb", *args], capture_output=True, check=False).stdout
    return out if raw else out.decode(errors="replace").strip()


def sh(command):
    return adb("shell", command)


def report(step, ok, note):
    results.append((step, ok))
    print(f"{'PASS' if ok else 'FAIL'}  step {step}: {note}", flush=True)


class Phone:
    def __init__(self, page):
        self.page = page

    def js(self, code, arg=None):
        return self.page.evaluate(code, arg)

    def where(self, selector, dx=0.5, dy=0.5):
        """Screen position of a point in an element. One harmless tap measures where the page starts."""
        self.js("s => document.querySelector(s).scrollIntoView({ block: 'center' })", selector)
        time.sleep(0.4)
        w, h = map(int, re.findall(r"(\d+)x(\d+)", sh("wm size"))[-1])
        if int(re.search(r"\d", sh("dumpsys input | grep -m1 -i 'orientation'") or "0")[0]) % 2:
            w, h = h, w
        self.js("""() => { window.seen = null; const eat = e => {
            e.preventDefault(); e.stopImmediatePropagation();
            if (e.type === 'pointerdown') window.seen = [e.clientX, e.clientY];
            if (e.type === 'click') for (const t of kinds) removeEventListener(t, eat, true); };
            const kinds = ['pointerdown', 'pointerup', 'touchstart', 'touchend',
                'mousedown', 'mouseup', 'click'];
            for (const t of kinds) addEventListener(t, eat, { capture: true, passive: false });
            setTimeout(() => { for (const t of kinds) removeEventListener(t, eat, true); }, 700); }""")
        sh(f"input tap {w // 2} {h // 2}")
        time.sleep(0.9)
        x, y, ratio, b = self.js(
            """s => { const b = document.querySelector(s).getBoundingClientRect();
            return [...window.seen, devicePixelRatio, [b.x, b.y, b.width, b.height]]; }""",
            selector,
        )
        return (
            round(w // 2 + (b[0] + dx * b[2] - x) * ratio),
            round(h // 2 + (b[1] + dy * b[3] - y) * ratio),
        )

    def tap(self, selector, dx=0.5, dy=0.5):
        x, y = self.where(selector, dx, dy)
        sh(f"input tap {x} {y}")
        time.sleep(0.4)

    def drag(self, selector, a, b, ms=400):
        (x0, y0), (x1, y1) = self.where(selector, *a), self.where(selector, *b)
        sh(f"input swipe {x0} {y0} {x1} {y1} {ms}")
        time.sleep(0.4)

    def tap_screen(self, pattern, wait=10):
        """Tap something outside the page, such as a menu entry or a photo in Android's picker."""
        end = time.time() + wait
        while time.time() < end:
            sh("uiautomator dump /sdcard/agvm-ui.xml")
            for node in re.findall(r"<node [^>]*>", sh("cat /sdcard/agvm-ui.xml; rm /sdcard/agvm-ui.xml")):
                text = " ".join(re.findall(r'(?:text|content-desc|resource-id)="([^"]+)"', node))
                box = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', node)
                if box and re.search(pattern, text):
                    x0, y0, x1, y1 = map(int, box.groups())
                    sh(f"input tap {(x0 + x1) // 2} {(y0 + y1) // 2}")
                    time.sleep(0.6)
                    return True
        return False

    def choose(self, menu, value):
        name = self.js(
            "([m, v]) => document.querySelector(`#${m} option[value='${v}']`).textContent", [menu, value]
        )
        self.tap(f"#{menu}")
        return self.tap_screen(f"^{re.escape(name)}( |$)")

    def ready(self, seconds=20):
        t0 = time.time()
        self.page.wait_for_function(
            """() => { const w = document.getElementById('way').value,
            l = document.getElementById('left').value;
            return current && !working && current.ways[w] && (!l || current.ways[l]); }""",
            timeout=seconds * 1000,
        )
        return time.time() - t0

    def python(self, seconds=300):
        t0 = time.time()
        self.page.wait_for_function("working", timeout=30_000)
        self.page.wait_for_function("!working", timeout=seconds * 1000)
        self.ready(seconds)
        return time.time() - t0, self.page.inner_text("#status")

    def value(self):
        return int(self.page.input_value("#slider"))

    def shown(self):
        return self.js("document.getElementById('memory').toDataURL()")


def photo(file):
    """A 12-megapixel upright photo, stored sideways as phones do."""
    exif = Image.Exif()
    exif[274] = 6
    Image.open(CAT).convert("RGB").resize((4032, 3024), Image.Resampling.BICUBIC).save(
        file, quality=92, exif=exif
    )


def run(p, url, emulator):
    url += f"?check={int(time.time())}"  # so that the tab can be told from older ones
    adb("forward", "tcp:9333", "localabstract:chrome_devtools_remote")
    sh(
        "am start -n com.android.chrome/com.google.android.apps.chrome.Main "
        f"-a android.intent.action.VIEW -d '{url}'"
    )
    for left in range(10, -1, -1):  # Chrome needs a moment to answer
        time.sleep(3)
        try:
            browser = p.chromium.connect_over_cdp("http://127.0.0.1:9333")
            break
        except Exception:
            if not left:
                raise
    page = next(g for c in browser.contexts for g in c.pages if g.url.startswith(url))
    page.set_default_timeout(60_000)
    f = Phone(page)

    t0 = time.time()
    page.reload(wait_until="commit")
    page.wait_for_function("typeof current !== 'undefined' && current")
    report(1, time.time() - t0 < 5, f"a picture after {time.time() - t0:.1f} s")
    report(1, not f.js("document.documentElement.scrollWidth > innerWidth"), "no sideways scrolling")

    for speed, ms in (("slowly", 1500), ("fast", 120)):
        for start in (0.02, 0.3, 0.9):
            f.js("slider.value = 0; step()")
            old = f.shown()
            f.drag("#slider", (start, 0.5), (0.6, 0.5), ms)
            report(
                2,
                10 <= f.value() <= 18 and f.shown() != old,
                f"dragged {speed} from {start:.0%} to 60% of the strip: strength {f.value()} of 24",
            )
    f.js("slider.value = 0; step()")
    f.tap("#play")
    time.sleep(0.5)
    playing = f.js("!!timer")
    f.drag("#slider", (0.5, 0.5), (0.3, 0.5))
    now = f.value()
    time.sleep(0.8)
    report(3, playing and f.value() == now, f"plays, and stops at {now} when dragged")

    for way in ("soften", "fade", "desaturate", "simplify", "progressive", "defocus", "remove"):
        ok = f.choose("way", way)
        report(4, ok and page.input_value("#way") == way, f"{way} loaded in {f.ready():.1f} s")
    f.choose("way", "defocus")
    f.choose("left", "remove")
    f.ready()
    f.tap("#match")
    db = [float(re.search(r"([\d.]+) dB", page.inner_text(i))[1]) for i in ("#srcinfo", "#meminfo")]
    report(
        5,
        page.is_checked("#match") and abs(db[0] - db[1]) < 0.6 and f.js("source.toDataURL()") != f.shown(),
        f"dB values {db}, pictures differ",
    )
    f.tap("#match")
    f.choose("left", "")
    f.choose("way", "remove")
    f.ready()

    f.js("slider.value = 0; step()")
    f.tap("#memory", 0.45, 0.35)
    report(7, page.inner_text("#picked").startswith("One "), page.inner_text("#picked"))
    f.tap("#area")
    f.drag("#memory", (0.2, 0.15), (0.7, 0.6))
    report(7, "parts selected" in page.inner_text("#picked"), page.inner_text("#picked"))
    f.tap("#name")
    sh("input text 'testlabel'")
    time.sleep(0.5)
    report(6, f.js("visualViewport.scale") == 1, "the page does not zoom when typing")
    sh("input keyevent 66")
    took, status = f.python()
    f.js("document.activeElement.blur()")  # puts the keyboard away
    time.sleep(1)
    report(8, "Labeled" in status, f"{status} ({took:.0f} s, first use)")

    with tempfile.TemporaryDirectory() as t:
        file = Path(t) / "agvm-test.jpg"
        photo(file)
        sh(f"mkdir -p {PHOTOS}")
        adb("push", str(file), f"{PHOTOS}/{file.name}")
    sh("content call --uri content://media --method scan_volume --arg external_primary")
    time.sleep(4)
    f.tap("label.file")
    time.sleep(2)
    if f.tap_screen(r"^\S+ (photo )?taken on", 15):  # the newest photo, which is ours
        f.tap_screen(r"^(Add|Done|Select)\b", 2)
        took, status = f.python()
        w, h = f.js("[current.w, current.h]")
        report(10, status.startswith("Drag") and h > w, f"12 MP JPEG in {took:.0f} s, upright as {w} × {h}")
    else:
        report(10, False, "could not find the test photo in Android's picker")
        sh("input keyevent 4")
    f.tap("#snap")
    f.tap_screen(r"^(While using the app|Allow)", 3)
    if emulator:
        f.tap_screen(r"^(NEXT|Next)", 4)
        time.sleep(15)  # the emulated camera starts slowly
        f.tap_screen(r"Shutter$", 10)
        time.sleep(3)
        f.tap_screen(r"done_button|Done$", 15)
    else:
        print(
            "      Now take a photo with the phone held upright, and accept it. Waiting two minutes.",
            flush=True,
        )
    try:
        page.wait_for_function("working", timeout=30_000 if emulator else 120_000)
        took, status = f.python()
        w, h = f.js("[current.w, current.h]")
        report(9, status.startswith("Drag") and h > w, f"camera photo in {took:.0f} s, shown as {w} × {h}")
    except Exception as exc:
        report(9, False, f"no photo came back from the camera ({type(exc).__name__})")
    for way in ("fade", "simplify", "defocus"):
        f.choose("way", way)
        took, _ = f.python()
        report(11, took < 30, f"{way} on the photo in {took:.0f} s")

    f.js("slider.value = 9; step()")
    before = sh("settings get system accelerometer_rotation"), sh("settings get system user_rotation")
    sh("settings put system accelerometer_rotation 0; settings put system user_rotation 1")
    time.sleep(2)
    wide = f.js("innerWidth > innerHeight && document.documentElement.scrollWidth <= innerWidth")
    sh("settings put system user_rotation 0")
    time.sleep(2)
    sh(
        f"settings put system user_rotation {before[1]}; "
        f"settings put system accelerometer_rotation {before[0]}"
    )
    report(12, wide and f.value() == 9, "turned and back, nothing cut off, strength kept")
    sh("input keyevent 3")
    time.sleep(62)
    sh("am start -n com.android.chrome/com.google.android.apps.chrome.Main")
    time.sleep(2)
    f.drag("#slider", (0.4, 0.5), (0.8, 0.5))
    report(
        13,
        f.value() > 12 and f.js("Object.keys(current.ways).length") > 1,
        "still works after a minute away",
    )

    # Playwright takes over downloads when it connects. Give them back to Chrome.
    browser.new_browser_cdp_session().send("Browser.setDownloadBehavior", {"behavior": "default"})
    name = "agvm-check"
    f.js("n => { current.name = n; }", name)
    for button, file in (("#png", f"{name}-memory.png"), ("#json", f"{name}.json")):
        f.tap(button)
        time.sleep(1)
        f.tap_screen(r"^(Download|Allow|Continue)( |$)", 2)
        time.sleep(3)
        data = adb("exec-out", "cat", f"/sdcard/Download/{file}", raw=True)
        try:
            note = (
                f"picture {Image.open(io.BytesIO(data)).size}"
                if file.endswith("png")
                else f"memory with {len(json.loads(data)['nodes'])} nodes"
            )
            report(14, True, f"{file} is in Downloads and valid: {note}")
        except Exception as exc:
            report(14, False, f"{file}: {type(exc).__name__}, {len(data)} bytes")
    sh(f"rm -f /sdcard/Download/{name}-memory.png /sdcard/Download/{name}.json")


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--url", default=LIVE)
    a = a.parse_args()
    if adb("get-state") != "device":
        print("No phone found. Connect one, unlock it, and allow USB debugging.")
        return 2
    emulator = sh("getprop ro.kernel.qemu") == "1" or sh("getprop ro.boot.qemu") == "1"
    chrome = re.search(r"versionName=(\S+)", sh("dumpsys package com.android.chrome"))
    print(
        f"{'EMULATOR, not a phone test' if emulator else 'PHYSICAL PHONE'}: "
        f"{sh('getprop ro.product.model')}, "
        f"Android {sh('getprop ro.build.version.release')}, Chrome {chrome[1] if chrome else '?'}",
        flush=True,
    )
    try:
        with sync_playwright() as p:
            run(p, a.url, emulator)
    finally:
        sh(
            f"rm -rf {PHOTOS}; content call --uri content://media --method scan_volume --arg external_primary"
        )
        adb("forward", "--remove", "tcp:9333")
    print(
        "Left for a person: whether the camera photo looks right (9), "
        "opening the saved files in the Files app (14), 15, 16 and 17."
    )
    return sum(not ok for _, ok in results)


if __name__ == "__main__":
    sys.exit(main())
