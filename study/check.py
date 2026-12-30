"""Walk through the study page as a participant would (needs playwright, see demo/check.py).

    python study/build.py && python study/check.py
"""

import functools
import json
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demo"))
from check import Quiet, open_browser  # noqa: E402


def walk(p, name, url, folder, person):
    browser, context = open_browser(p, name)
    page, errors, hosts = context.new_page(), [], set()
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: hosts.add((r.method, r.url.split("/")[2])) if "//" in r.url else None)
    context.add_init_script("""const f = window.fetch; window.fetch = (...a) => f(...a).then(r => {
        const j = r.json.bind(r); r.json = () => j().then(p => { p.seconds = 0.12; return p; });
        return r; });""")
    page.goto(url)
    page.fill("#p", str(person))
    page.click("text=Continue")
    assert page.locator("text=Start").is_disabled()
    page.check("#ok")
    page.click("text=Start")
    page.click("text=Start practice")

    def answer(words, sure):
        page.click("#know")
        page.click("text=Go on")
        assert "type a few words" in page.inner_text(".err")
        page.fill("#t", words)
        page.click(".scale label >> nth=" + str(sure - 1))
        page.click("text=Go on")
    for k in range(26):
        page.wait_for_selector("#know, button:has-text('Practice is over'), h1:has-text('Practice is over')")
        if page.locator("h1:has-text('Practice is over')").count():
            page.click("text=Continue")
            page.wait_for_selector("#know")
        if k % 3 != 2:
            answer(f"thing {k}", 1 + k % 5)
        if k == 4:
            answer("=second thought", 5)
        page.wait_for_selector("text=This is the original")
        if k % 3 != 2:
            page.click("#same")
        else:
            page.click("text=Next picture")
            assert "type a few words" in page.inner_text(".err")
            page.fill("#t", "seen only at the end")
            page.click("text=Next picture")
        if k == 10:                             # closing the page loses nothing
            page.wait_for_selector("#know")
            page.goto(url + f"?p={person}")
            assert "11 of 26" in page.inner_text(".card")
            page.click("text=Continue")
    page.wait_for_selector("text=Thank you")
    with page.expect_download() as d:
        page.click("#s")
    out = Path(folder) / d.value.suggested_filename
    d.value.save_as(out)
    data = json.loads(out.read_text())
    assert out.name == f"answers-{person:02d}.json" and len(data["trials"]) == 26
    assert all(0 <= a["level"] <= 8 and 1 <= a["sure"] <= 5 for t in data["trials"] for a in t["answers"])
    assert len(data["trials"][4]["answers"]) == 2
    assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
    page.goto(url + f"?p={person + 1}")         # the next person on the same device
    assert f"participant {person}" in page.inner_text("h1") and page.locator("#d").is_disabled()
    assert not errors and len(hosts) == 1 and {m for m, _ in hosts} == {"GET"}, (errors, hosts)
    print("ok   ", name, out.name)
    browser.close()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(HERE / "dist")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        for n, setup in enumerate(sys.argv[1:] or ["chrome", "firefox", "webkit", "iphone", "android"], 1):
            walk(pw, setup, f"http://127.0.0.1:{server.server_port}/", tmp, n)
        # The saved files must go through the first step of the analysis.
        files = sorted(map(str, Path(tmp).glob("*.json")))
        subprocess.run([sys.executable, str(HERE / "analyze.py"), "sheet", *files], check=True, cwd=tmp)
        assert "'=second thought" in (Path(tmp) / "rate-1.csv").read_text(encoding="utf-8-sig")
