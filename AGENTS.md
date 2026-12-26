# AGENTS.md

Guidance for coding agents and people working in this repository. [README.md](README.md) says what it is; `docs/` has one
guide per package.

## Commands

```bash
pip install -e ".[train,dev]"                               # add intake for the model that reads descriptions
python -m pytest -n auto --dist loadgroup -m "not slow"     # minutes; what CI runs, split over several machines
python -m pytest -n auto --dist loadgroup                   # adds searches and training runs of minutes each
ruff check . && ruff format --check .
```

## Rules

- **Layers.** `actions < reward < households < envs < oracle < baselines < intake < train < eval < intake_lab`. A package
  never imports a later one, late imports included (`tests/test_layers.py`).
- **No real household, ever.** No name, employer or balance of a real person in a file, a test, a commit message or a pull
  request. Training, evaluation and dataset code takes seeds and counts, and calls `guards.require_synthetic_source` on every
  path it is given. Only the adviser and the intake session may read a real household's file.
- **No machine details.** No local paths, host names or processor models.
- **Results are reported whichever way they fall**, with the sample size and an interval over households.
- **Choose on `validation`.** `test` and the held-out splits are for numbers that change nothing afterwards.
- **Randomness comes from seeds.** The same seeds and code give the same bytes. A change that moves results on purpose raises
  the version it belongs to (`RESULT_VERSION`, `GENERATOR_VERSION`, `RECORD_VERSION`, `ADVICE_VERSION`).
- Every Python file starts with the license header. Line length is 120.

## Releasing

1. Set `version` in `pyproject.toml` through a pull request. Pre-releases look like `0.1.0a1`.
2. Tag the merged commit with `v` and that version, and push the tag.
3. Run the Publish workflow from the tag, to `testpypi` first and then to `pypi`:
   `gh workflow run publish.yml --ref v0.1.0a1 -f index=testpypi`. It refuses a tag that does not match the version.

`life-model` is capped below its next minor version. Raise the cap in its own pull request, with the scores that moved.
