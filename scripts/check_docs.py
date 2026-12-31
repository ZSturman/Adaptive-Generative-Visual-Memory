"""Check the README and the guide: every `agvm` command and Python block runs, every link resolves.

    python scripts/check_docs.py [--online]

Commands run in a temporary folder with the installed ``agvm``, so running
this with a clean environment's Python also tests the built package.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "ZSturman/Adaptive-Generative-Visual-Memory"
OWN = re.compile(rf"https://(?:raw\.githubusercontent\.com/{REPO}/main|github\.com/{REPO}/blob/main)/(.*)")


def links(online: bool) -> list:
    bad = []
    for doc in [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "demo/README.md",
                ROOT / "study/README.md", ROOT / "study/CHECKLIST.md",
                ROOT / "demo/DEVICE_CHECKLIST.md", *ROOT.glob("docs/*.md")]:
        if subprocess.run(["git", "check-ignore", "-q", str(doc)], cwd=ROOT).returncode == 0:
            continue
        for url in sorted(set(re.findall(r"\]\((\S+?)\)", doc.read_text(encoding="utf-8")))):
            own = OWN.match(url)
            target = ROOT / own.group(1) if own else None if "://" in url else doc.parent / url
            if target is not None and not Path(str(target).split("#")[0]).exists():
                bad.append(f"{doc.name}: {url}")
            if online and "://" in url:
                try:
                    ask = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (link check)"})
                    urllib.request.urlopen(ask, timeout=30).close()
                except Exception as exc:
                    bad.append(f"{doc.name}: {url} ({exc})")
    return bad


def commands() -> list:
    bad = []
    text = "\n".join((ROOT / d).read_text(encoding="utf-8") for d in ("README.md", "docs/GETTING_STARTED.md"))
    agvm = [sys.executable, "-m", "agvm"]
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("photo.jpg", "coffee.jpg"):
            shutil.copy(ROOT / "docs/images/source/coffee.jpg", Path(tmp) / name)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        found = [ln.split("#")[0].strip() for b in re.findall(r"```bash\n(.*?)```", text, re.S)
                 for ln in b.splitlines() if ln.startswith("agvm ")]
        found.sort(key=lambda c: (".jpg -o" not in c and " encode " not in c, "decay" not in c))
        jobs = [(c, f'"{sys.executable}" -m {c}') for c in found]
        jobs += [("python block", [sys.executable, "-c", b])
                 for b in re.findall(r"```python\n(.*?)```", text, re.S)]
        jobs += [(f"{c} --help", [*agvm, c, "--help"]) for c in
                 ("encode forget styles render decay compare summary inspect update recall validate gallery "
                  "encode-rgbd render-rgbd").split()]
        for name, cmd in jobs:
            run = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=tmp, env=env,
                                 capture_output=True, text=True)
            print("ok  " if run.returncode == 0 else "FAIL", name)
            if run.returncode:
                bad.append(f"{name}: {run.stderr.strip()[-300:]}")
    return bad


if __name__ == "__main__":
    problems = links("--online" in sys.argv) + commands()
    print("\n".join(problems) or "README and links are fine")
    sys.exit(bool(problems))
