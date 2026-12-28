# Next steps

## Releasing 0.2.0a1 (needs the maintainer's PyPI account)

1. On [PyPI](https://pypi.org/manage/account/publishing/) and, for a rehearsal, on [TestPyPI](https://test.pypi.org/manage/account/publishing/), add a pending publisher: project `agvm`, owner `ZSturman`, repository `Adaptive-Generative-Visual-Memory`, workflow `publish-pypi.yml`, environment `pypi` (or `testpypi`). The GitHub environments exist already.
2. Rehearse: `gh workflow run publish-pypi.yml -f ref=main -f index=testpypi`
3. Release: `git tag v0.2.0a1 && git push origin v0.2.0a1`. The tag runs the tests, builds, and publishes.

## Worth doing next

- **Run the small study with people** in [EVALUATION.md](EVALUATION.md).
- **Soften shapes as they are forgotten.** Blur of equal error keeps the subject recognizable longer. Letting shapes lose their edges before they vanish might close that gap, and the test to check it exists.
- **Find subjects automatically**, as an optional extra. Labels protect parts but do not yet help recognition.
- **SVG export**, so memories open in drawing tools.
- **More speed.** See the list in [BENCHMARKS.md](BENCHMARKS.md#speed).

## Known open points

- Importance models are nearly tied on average ([benchmarks](BENCHMARKS.md)).
- Color + depth encoding is a prototype and has only been tested on synthetic scenes.

---

## Reconciliation record

An audit of the project in October 2026 left three open findings. Their state in 0.2.0a1:

| Finding | State |
|---|---|
| Tests could not run because `pytest` was missing from the environment | Resolved. The environment is rebuilt from `pyproject.toml`, and CI runs the suite on every pull request |
| Importing `agvm` had not been checked for side effects | Resolved. Importing defines functions only. A test runs `agvm validate` from an empty folder and confirms that it writes nothing |
| The smallest useful result was not agreed | Proposed: encode a photo, forget half of it, and still recognize the scene. The [benchmarks](BENCHMARKS.md) show how far that holds. The maintainer has the final say |
