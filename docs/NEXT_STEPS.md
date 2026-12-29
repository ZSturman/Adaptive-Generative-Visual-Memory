# Next steps

## Releasing 0.2.0a1 (needs the maintainer's PyPI account)

The release is commit `620e872879bb27c70ae5ddbffbe5f0add8d719ea`. `main` may move on to 0.3 before it is published, so **always name the commit, not `main`**.

**1. Tell PyPI to trust this repository.** Sign in at <https://pypi.org/manage/account/publishing/>, go to *Add a new pending publisher*, choose *GitHub*, and enter exactly:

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

**3. Release.** Pushing the tag runs the tests, builds, and publishes. A version number can never be used twice on PyPI.

```bash
git tag v0.2.0a1 620e872879bb27c70ae5ddbffbe5f0add8d719ea
git push origin v0.2.0a1
```

**4. Check.** In a new virtual environment: `pip install --pre agvm==0.2.0a1 && agvm validate`

## The 0.2.0a1 baseline

`tests/test_baseline.py` compares the default behavior with stored output of 0.2.0a1. To run that version itself:

```bash
pip install git+https://github.com/ZSturman/Adaptive-Generative-Visual-Memory@620e872
```

## Worth doing next

- **Run the study with people.** [`study/`](../study/README.md) has everything. It decides whether `defocus` should become the default, because the automatic measures contradict each other.
- **Close the rest of the gap to blur.** Softening shapes one by one [did not help](DEGRADATION.md). `defocus` halved the gap. Choosing the order by what viewers recognize, not by pixel error, has not been tried.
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
