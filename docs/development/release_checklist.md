# Release checklist (maintainers)

## Repository setup (once)

The repository lives at https://github.com/teddy4445/srdiscovery.

1. **Settings → Pages**: set *Source* to **GitHub Actions**. The `docs` workflow then
   publishes the documentation site to https://teddy4445.github.io/srdiscovery/ on every push to `main`.
2. In **Actions**, confirm `core` is green on Python 3.11–3.13 (tests, golden smoke
   values, typing, wheel check, board stylesheet, docs build). Trigger `integrations`
   and `reproduce` once by hand; afterwards they run on their schedules.
3. **Settings**: protect `main` and require `core`; enable Dependabot for GitHub
   Actions; upload `docs/assets/social-preview.png` as the social preview; add the
   description and topics (`symbolic-regression`, `equation-discovery`,
   `scientific-machine-learning`, `physics-informed`, `genetic-programming`, `python`).
4. Optional: connect Zenodo so tagged releases get a DOI (`CITATION.cff` is present).

## Pre-push checks

```bash
uv sync --all-packages --extra dev --locked
uv run ruff check .
uv run mypy
uv run pytest -q tests
uv run pytest -q benchmarks/tests
uv run srbench verify-smoke --strict
uv run python tools/check_wheel.py
uv run --extra docs mkdocs build --strict
```

## Each release

1. Move the `[Unreleased]` section of `CHANGELOG.md` under the new version and date.
2. Set the version in `src/srdiscovery/_version.py` and `CITATION.cff`; keep
   `benchmarks/pyproject.toml` in step.
3. Run the pre-push checks, commit, and tag: `git tag -a v0.1.0 -m "srdiscovery 0.1.0"`.
4. Build and upload: `uv build --package srdiscovery` then `uv publish` (the wheel
   contains only the library; `srbench` is not published).
5. The documentation site updates itself from `main` (`.github/workflows/docs.yml`).

## Open external inputs

Original code, restricted data and model weights that some benchmark recipes still
need are listed in `benchmarks/docs/pending_inputs.md`. Real-model LLM replay fixtures
are recorded with `benchmarks/tools/record_llm_fixture.py --provider transformers`.
