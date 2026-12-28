# Next steps

## Before releasing 0.2.0a1 (needs the maintainer)

1. Review and merge `dev/0.2.0`. README images load from `main`, so they appear only after the merge.
2. On PyPI, add a pending trusted publisher: project `agvm`, workflow `publish-pypi.yml`, environment `pypi`. Create the `pypi` environment on GitHub, ideally with yourself as required reviewer.
3. Set the release date in `CHANGELOG.md`, then tag `v0.2.0a1`. Pushing the tag publishes.
4. After the release, change the README install section to `pip install --pre agvm`.
5. Decide whether and where to host the browser demo ([notes](../demo/README.md)).

## Worth doing next

- **Ask people.** Show faded pictures at several strengths and ask what they see. Without this there is no evidence about what matters to a viewer.
- **Give shapes meaning.** Keep faces or main objects longer by using a segmentation or face detector as an optional extra. The present models cannot tell a face from a wall.
- **Speed.** Fitting is single-threaded NumPy.
- **SVG export**, so memories open in drawing tools.
- **Try the demo in Safari, Firefox and on a phone.**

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
