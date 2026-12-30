# Next steps

## Releasing 0.2.0a1 (needs the maintainer's PyPI account)

The release is commit `620e872879bb27c70ae5ddbffbe5f0add8d719ea`. `main` may move on to 0.3 before it is published, so **always name the commit, not `main`**.

**1. Tell PyPI to trust this repository.** *Not working yet.* A pending publisher was reported as added on 29 December 2026, but PyPI answered `invalid-publisher` to all three upload attempts that day: no publisher matches the values below. TestPyPI is not set up. Sign in at <https://pypi.org/manage/account/publishing/>, go to *Add a new pending publisher*, choose *GitHub*, and enter exactly:

| Field | Value |
|---|---|
| PyPI Project Name | `agvm` |
| Owner | `ZSturman` |
| Repository name | `Adaptive-Generative-Visual-Memory` |
| Workflow name | `publish-pypi.yml` |
| Environment name | `pypi` |

For a rehearsal, do the same at <https://test.pypi.org/manage/account/publishing/> (a separate account) with environment `testpypi`. No token or secret is needed, and the GitHub environments exist. A pending publisher does not reserve the name, so do not wait long between steps 1 and 3.

**2. Rehearse (optional).**

```bash
gh workflow run publish-pypi.yml -f ref=620e872879bb27c70ae5ddbffbe5f0add8d719ea -f index=testpypi
```

**3. Release.** The tag `v0.2.0a1` is pushed and points to the release commit. Its tests and build passed, and only the upload failed, so nothing is on PyPI. Do not move the tag. Once step 1 is right, repeat the upload:

```bash
gh run rerun 52650941592 --failed
```

**4. Check.** In a new virtual environment: `pip install --pre agvm==0.2.0a1 && agvm validate`

## The 0.2.0a1 baseline

`tests/test_baseline.py` compares the default behavior with stored output of 0.2.0a1. To run that version itself:

```bash
pip install git+https://github.com/ZSturman/Adaptive-Generative-Visual-Memory@620e872
```

## Before releasing 0.3.0

Needed:

- [ ] 0.2.0a1 is on PyPI and installs, so that 0.3.0 is an update and not a first attempt.
- [ ] CI is green on `main`, including the oldest supported versions.
- [ ] The required steps of the [phone checklist](../demo/DEVICE_CHECKLIST.md) pass on one iPhone and one Android phone.
- [ ] Default results still match the 0.2.0a1 baseline (`tests/test_baseline.py`).
- [ ] New styles are still marked experimental everywhere, and the version number and changelog are final.

On the day, in one commit:

- [ ] `__version__ = "0.3.0"` in `agvm/__init__.py`
- [ ] `CHANGELOG.md`: *Unreleased* becomes *0.3.0* with the date, and the links at the end follow
- [ ] `README.md`: drop "These are in the development version, so install from GitHub to try them", and `--pre` in the install command
- [ ] Merge, wait for CI, then tag that commit `v0.3.0`. The tag publishes

**The study is not needed** for a release that keeps `remove` as the default. It is needed for any claim about people, and for changing the default.

## Worth doing next

- **Run the study with people.** [`study/`](../study/README.md) has everything. Start with the [checklist](../study/CHECKLIST.md). `defocus` stays experimental unless the result meets the [rule written beforehand](EVALUATION.md#when-would-defocus-become-the-default).
- **Try the demo on real phones** with this [checklist](../demo/DEVICE_CHECKLIST.md).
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
