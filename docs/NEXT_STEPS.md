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

<!-- WORKSPACE-VERIFICATION:START -->
## Workspace verification continuation — 2026-10-05

Current state: CLI / analysis software; earlier REVIEW REQUIRED. Startup observations and commands are in [README](<../README.md>).

### Completed

- Reviewed the retained project inventory and earlier validation evidence.
- Added current install/start instructions and preserved existing documentation.
- Saved available real startup screenshots in `docs/images/`; failed targets retain diagnostic evidence.
- Better Workspace task IDs below use its canonical service records.

### Remaining work

- *Resolved on `dev/0.2.0`: the virtual environment was rebuilt and the suite runs.* **Adaptive Generative Visual Memory — Unblock tests validation in .** (`51a5103e-4c51-54fb-912a-bca740f5386f`; AGENT).
  Codex: At ., investigate pytest is not installed in the available project interpreter; rerun the recorded tests command.
- **Adaptive Generative Visual Memory — Confirm the smallest useful result described in README.md** (`963ff77a-44d4-5916-a7d6-ac6fa66d0a30`; USER + AGENT).
  Codex: Summarize the implemented flow and unfinished boundaries from the current source and audit results.
  User: Choose the intended acceptance scenario and confirm the feature boundary.
- **Adaptive Generative Visual Memory — Establish an isolated initialization check for __init__.py** (`2b020b86-b0d3-57c8-b6e9-8d307a87b64e`; AGENT).
  Codex: Inspect agvm/__init__.py for startup side effects and required configuration. Add or run a dry-run/help/temporary-fixture initialization check that cannot mutate Workspace data or external services, and document its expected output.

### Evidence and expected outcomes

- Current project findings and task links: [project reconciliation](WORKSPACE_RECONCILIATION.md).
- Rerun the README install/start sequence; expected result is its described UI/service or the same recorded blocker until repaired.
- Then perform the bounded canonical next action, keeping fixtures isolated.
- Product purpose, duplicate/consolidation decisions and any archive request need user judgment; no archive/publication was performed.

<!-- WORKSPACE-VERIFICATION:END -->

