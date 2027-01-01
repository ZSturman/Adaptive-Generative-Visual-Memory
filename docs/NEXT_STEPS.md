# Next steps

## How releases work

0.2.0a1 has been [on PyPI](https://pypi.org/project/agvm/) since 30 December 2026, built from commit `620e872879bb27c70ae5ddbffbe5f0add8d719ea` (tag `v0.2.0a1`).

Pushing a version tag runs the tests, builds, and publishes with [trusted publishing](https://docs.pypi.org/trusted-publishers/), so there is no token to keep. PyPI trusts this repository, the workflow `publish-pypi.yml` and the environment `pypi`. All three must match exactly: the first uploads were refused with `invalid-publisher` because the environment had been saved as `pipit`. If only the upload fails, repeat it with `gh run rerun RUN --failed`. Do not move the tag. A version number can never be used twice on PyPI.

TestPyPI is not set up. A rehearsal there would need a publisher at <https://test.pypi.org/manage/account/publishing/> with environment `testpypi`.

## The 0.2.0a1 baseline

`tests/test_baseline.py` compares the default behavior with stored output of 0.2.0a1. To run that version itself:

```bash
pip install agvm==0.2.0a1
```

## 0.3.0

Released on 1 January 2027. Checked before the release:

- Tests on Python 3.10 to 3.13, the oldest supported versions, Windows and macOS.
- Default results still match the 0.2.0a1 baseline (`tests/test_baseline.py`).
- The required steps of the [device checklist](../demo/DEVICE_CHECKLIST.md) on a physical iPhone and iPad.
- **Not checked: a physical Android phone.** The demo passes on an emulator only. The maintainer decided that this does not hold back the Python package.

The study with people is not needed while `remove` stays the default. It is needed for any claim about people, and for changing the default.

## Worth doing next

- **Run `python demo/android.py` on a real Android phone**, and enter the result in the checklist.
- **Run the study with people.** [`study/`](../study/README.md) has everything. Start with the [checklist](../study/CHECKLIST.md). `defocus` stays experimental unless the result meets the [rule written beforehand](EVALUATION.md#when-would-defocus-become-the-default).
- **Close the rest of the gap to blur.** Softening shapes one by one [did not help](DEGRADATION.md). `defocus` halved the gap. Choosing the order by what viewers recognize, not by pixel error, has not been tried.
- **Find subjects automatically**, as an optional extra. Labels protect parts but do not yet help recognition.
- **SVG export**, so memories open in drawing tools.
- **More speed.** See the list in [BENCHMARKS.md](BENCHMARKS.md#speed).

## Known open points

- NumPy 2.0 to 2.3.0 gives false "divide by zero" and "overflow" warnings on newer Macs (measured on an M5 Pro), even for a product of ones. Results are the same. The command line hides them; Python code that uses `agvm` still sees them. Python 3.10 cannot avoid them, because 2.2.6 is its newest NumPy. We do not restrict versions for this.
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
