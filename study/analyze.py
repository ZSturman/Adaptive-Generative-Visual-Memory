"""Turn saved answers into results. Run the steps in order:

    python study/analyze.py sheet answers/*.json     # writes rate-1.csv and rate-2.csv, one per rater
    python study/analyze.py agree                    # agreement; writes settle.csv for the differences
    python study/analyze.py report answers/*.json    # results, from rate-*.csv and settle.csv
    python study/analyze.py simulate                 # try all of it with made-up participants

Raters fill the ``mark`` column: 2 the subject is named, 1 only the scene or a
related thing, 0 wrong. They never see the condition or the level. Files are
read and written in the current folder.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEY = HERE / "key.json"
AGAINST = "remove"


def load(files):
    key = json.loads(KEY.read_text())
    people = [json.loads(Path(f).read_text()) for f in files]
    if not people:
        sys.exit("no answer files given")
    seen = [p["participant"] for p in people]
    if len(set(seen)) < len(seen):
        sys.exit("two files have the same participant number")
    for p in people:
        if p["build"] != key["build"]:
            sys.exit(f"participant {p['participant']} saw build {p['build']}, but key.json is {key['build']}")
    return key, people


def answers(key, people):
    """Every distinct (photo, answer) pair; identical answers are rated once."""
    out = {}
    for p in people:
        for t in p["trials"]:
            if not t["practice"]:
                file = key["trials"][t["id"]]["file"]
                for text in [a["text"] for a in t["answers"]] + [t["original"]]:
                    out[file, " ".join(text.lower().split())] = key["trials"][t["id"]]["shows"]
    return out


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "it shows", "answer", "mark"])
        w.writerows(rows)


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    bad = [r["answer"] for r in rows if r["mark"].strip() not in ("0", "1", "2")]
    if bad:
        sys.exit(f"{path}: {len(bad)} answers have no mark of 0, 1 or 2, such as {bad[0]!r}")
    # A spreadsheet guard may have put an apostrophe in front.
    return {(r["photo"], r["answer"].removeprefix("'")): int(r["mark"]) for r in rows}


def sheet(files):
    pairs = answers(*load(files))
    for rater in (1, 2):
        rows = [(f, shows, "'" + a if a[:1] in "=+-@" else a, "") for (f, a), shows in pairs.items()]
        random.Random(rater).shuffle(rows)
        if os.path.exists(f"rate-{rater}.csv"):
            sys.exit(f"rate-{rater}.csv exists already; move it away first")
        write(f"rate-{rater}.csv", rows)
    print(f"{len(pairs)} different answers -> rate-1.csv, rate-2.csv")


def kappa(a, b) -> float:
    a, b = np.array(a), np.array(b)
    chance = sum((a == v).mean() * (b == v).mean() for v in (0, 1, 2))
    return 1.0 if chance == 1 else float(((a == b).mean() - chance) / (1 - chance))


def agree():
    one, two = read("rate-1.csv"), read("rate-2.csv")
    if set(one) != set(two):
        sys.exit("the two rating files do not hold the same answers")
    print(f"Same mark: {np.mean([one[k] == two[k] for k in one]):.0%}, "
          f"Cohen's kappa {kappa([one[k] for k in one], [two[k] for k in one]):.2f}")
    differ = [k for k in one if one[k] != two[k]]
    if differ and os.path.exists("settle.csv"):
        sys.exit("settle.csv exists already; move it away first")
    write("settle.csv", [(f, f"marks: {one[f, a]} and {two[f, a]}", a, "") for f, a in differ])
    print(f"{len(differ)} answers to settle together -> settle.csv" if differ else "Nothing to settle.")


def outcomes(key, people, marks):
    """Forgetting (percent) at which each subject was first named and then not changed to a wrong answer."""
    rows = []
    for p in people:
        for t in p["trials"]:
            if t["practice"]:
                continue
            k = key["trials"][t["id"]]

            def mark(text):
                return marks[k["file"], " ".join(text.lower().split())]
            named = 0.0             # never named before the original appeared
            for a in reversed(t["answers"]):
                if mark(a["text"]) < 2:
                    break
                named = 100 * key["levels"][a["level"]]
            rows.append({"person": p["participant"], "file": k["file"], "kind": k["kind"],
                         "condition": k["condition"], "named": named, "known": mark(t["original"]) == 2,
                         "tries": len(t["answers"])})
    return rows


def difference(rows, a, b=AGAINST, rounds=4000, seed=0):
    """Mean of a - b within photos, resampling people and photos together."""
    people, files = sorted({r["person"] for r in rows}), sorted({r["file"] for r in rows})
    grid = {c: np.full((len(people), len(files)), np.nan) for c in (a, b)}
    for r in rows:
        if r["condition"] in grid:
            grid[r["condition"]][people.index(r["person"]), files.index(r["file"])] = r["named"]

    def mean(p, f):
        both = []
        for c in (a, b):
            g = grid[c][np.ix_(p, f)]
            n = (~np.isnan(g)).sum(0)
            both.append(np.where(n > 0, np.nansum(g, 0) / np.maximum(n, 1), np.nan))
        d = both[0] - both[1]
        d = d[~np.isnan(d)]
        return d.mean() if len(d) else np.nan
    rng = np.random.default_rng(seed)
    P, F = len(people), len(files)
    boot = [mean(rng.integers(0, P, P), rng.integers(0, F, F)) for _ in range(rounds)]
    return mean(np.arange(P), np.arange(F)), *np.nanpercentile(boot, [2.5, 97.5])


def report(files):
    key, people = load(files)
    one, two = read("rate-1.csv"), read("rate-2.csv")
    settled = read("settle.csv") if os.path.exists("settle.csv") else {}
    left = [k for k in one if one[k] != two[k] and k not in settled]
    if left:
        sys.exit(f"{len(left)} answers are not settled yet; run `agree` and fill settle.csv")
    rows = outcomes(key, people, {**one, **settled})
    conditions = list(dict.fromkeys(k["condition"] for k in key["trials"].values()))
    known = np.mean([r["known"] for r in rows])
    print(f"\n{len(people)} people, {len(rows)} answers. The original was named {known:.0%} of the time.")
    print("Higher means the subject was named earlier, when more was forgotten.\n")
    print("| condition | named at | difference from " + AGAINST + " (95% interval) |\n|---|---|---|")
    for c in conditions:
        d = ""
        if c != AGAINST:
            m, lo, hi = difference(rows, c)
            d = f"{m:+.1f} points ({lo:+.1f} to {hi:+.1f})"
        print(f"| {c} | {np.mean([r['named'] for r in rows if r['condition'] == c]):.0f}% | {d} |")
    print("\nBy kind of picture (a lead for later, not a finding):\n")
    print("| kind | " + " | ".join(conditions) + " |\n|" + "---|" * (len(conditions) + 1))
    for kind in dict.fromkeys(r["kind"] for r in rows):
        cells = [np.mean([r["named"] for r in rows if r["kind"] == kind and r["condition"] == c])
                 for c in conditions]
        print(f"| {kind} | " + " | ".join(f"{v:.0f}%" for v in cells) + " |")
    model = HERE.parent / "benchmarks/results/degradation-test.json.gz"
    if model.exists():
        clip = {}
        for r in json.loads(gzip.decompress(model.read_bytes()))["rows"]:
            if r["criterion"] == "error":
                clip.setdefault((r["image"], r["method"]), []).append((r["caption_a"] + r["caption_b"]) / 2)
        ours = {}
        for r in rows:
            ours.setdefault((r["file"], r["condition"]), []).append(r["named"])
        both = [k for k in ours if k in clip]
        a, b = ([np.mean(d[k]) for k in both] for d in (ours, clip))
        print(f"\nPeople against the automatic test, over {len(both)} pictures: "
              f"Spearman {spearman(a, b):.2f}")
    return rows


def spearman(a, b) -> float:
    def ranks(x):
        x = np.asarray(x)
        return np.array([(x < v).sum() + 0.5 * (x == v).sum() for v in x])
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def fake(plan, key, effect, rng, taste):
    """Made-up participants. ``effect`` is each condition's true advantage in points."""
    people = []
    for person, trials in enumerate(plan["trials"], 1):
        skill, out = rng.normal(0, 8), []
        for t in trials:
            k = key["trials"][t["id"]]
            at = 45 + taste.setdefault(k["file"], rng.normal(0, 18)) + skill + effect.get(k["condition"], 0)
            at += rng.normal(0, 15)
            level = next((i for i, v in enumerate(key["levels"]) if 100 * v <= at), None)
            said = []
            if level is not None:
                said.append({"level": level, "seconds": 3 * level, "text": k["shows"], "sure": 4})
            if level and rng.random() < 0.3:
                said.insert(0, {"level": level - 1, "seconds": 1, "text": "something round", "sure": 1})
            out.append({"id": t["id"], "practice": k["kind"] == "practice", "answers": said,
                        "original": k["shows"]})
        people.append({"build": key["build"], "participant": person, "trials": out})
    return people


def simulate():
    """Check the whole pipeline, and what size of difference 16 people can show."""
    plan, key = json.loads((HERE / "dist/plan.json").read_text()), json.loads(KEY.read_text())
    truth = {"defocus": 10, "progressive": 0, "blurred memory": 15}
    print("SIMULATED DATA. Made-up true differences:", truth)
    start = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            files = []
            for p in fake(plan, key, truth, np.random.default_rng(1), {}):
                files.append(f"answers-{p['participant']:02d}.json")
                Path(files[-1]).write_text(json.dumps(p))
            sheet(files)
            for rater in (1, 2):
                rows = list(csv.reader(open(f"rate-{rater}.csv", encoding="utf-8-sig")))[1:]
                write(f"rate-{rater}.csv",
                      [(*r[:3], "2" if r[1] == r[2] else str(int(rater == 2))) for r in rows])
            agree()
            rows = list(csv.reader(open("settle.csv", encoding="utf-8-sig")))[1:]
            write("settle.csv", [(*r[:3], "0") for r in rows])
            report(files)
        finally:
            os.chdir(start)
    print("\nChance of the 95% interval excluding zero, by true difference (200 made-up studies each):\n")
    print("| true difference | detected |\n|---|---|")
    for size in (0, 3, 5, 8, 12):
        hits = 0
        for n in range(200):
            people = fake(plan, key, {"defocus": size}, np.random.default_rng([size, n]), {})
            marks = {(f, a): 2 if a == shows else 0 for (f, a), shows in answers(key, people).items()}
            _, lo, hi = difference(outcomes(key, people, marks), "defocus", rounds=300, seed=n)
            hits += lo > 0 or hi < 0
        print(f"| {size} points | {hits / 2:.0f}% |")


if __name__ == "__main__":
    step, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if step in ("sheet", "report"):
        {"sheet": sheet, "report": report}[step](rest)
    elif step in ("agree", "simulate"):
        {"agree": agree, "simulate": simulate}[step]()
    else:
        sys.exit(__doc__)
