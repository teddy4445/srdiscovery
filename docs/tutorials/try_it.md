# Try every feature

A hands-on tour for checking an installation, or a release candidate: the automated
checks first, then each capability, the documentation site and the dashboard. Every
command runs from the repository root on a CPU-only machine.

## 0. Set up

```bash
uv sync --all-packages --extra dev --extra board --extra docs     # library + srbench + tools
# or, without uv:
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,board,docs]" && pip install -e benchmarks --no-deps
```

`uv run <command>` runs inside the environment; with a plain virtualenv, drop `uv run`.

## 1. Automated checks (about 10 minutes)

| Command | Expect |
|---|---|
| `uv run ruff check .` | `All checks passed!` |
| `uv run mypy` | `Success: no issues found` |
| `uv run pytest -q tests` | all pass (a few skips for optional extras) |
| `SRDISCOVERY_NO_EXTENSIONS=1 uv run pytest -q tests` | same result: the library does not depend on `srbench` |
| `uv run pytest -q benchmarks/tests` | all pass (skips for optional extras and reference profiles) |
| `uv run srbench verify-smoke --strict` | `all smoke recipes match their golden values` |
| `uv run python tools/check_wheel.py` | `wheel smoke ok … docs pages: …` (installs the wheel in a clean environment) |
| `uv run mkdocs build --strict` | builds `site/` with no warnings |

## 2. Capabilities

### Fit an equation from a CSV

```bash
uv run srdiscovery fit examples/data/hooke.csv --target force --seed 11 --output runs/try/hooke
uv run srdiscovery evaluate runs/try/hooke --data examples/data/hooke_heldout.csv --reference="-(k*x)"
```

Expect `selected: force = … k * x …`, test metrics close to R² = 1, and
`runs/try/hooke/report/report.md`. The distractor column `mass` should not appear.

### Python API and scikit-learn

```python
import numpy as np, srdiscovery
from srdiscovery.sklearn import SymbolicRegressor

X = np.random.default_rng(0).uniform(0.5, 2, (200, 2))
y = 3 * X[:, 0] / X[:, 1]
res = srdiscovery.fit(X, y, budget={"max_generations": 20})
print(res.best_equation, res.to_latex())
est = SymbolicRegressor(feature_names=["force", "area"]).fit(X, y)
print(est.equation_, est.score(X, y))
```

### Dynamics

```bash
uv run srdiscovery fit-dynamics examples/data/sho.csv --states x,v --time t --group-column group_id \
    --operators add,sub,mul --max-depth 3 --seed 11 --output runs/try/sho
```

Expect `dx/dt = v` and `dv/dt ≈ −4 x`, with rollout metrics on held-out trajectories.

### One script per capability

```bash
for f in examples/workflows/*.py; do echo "== $f"; uv run python "$f"; done
```

| Script | What to look for |
|---|---|
| `feature_groups.py` | at most one variable per group (`d`, not its duplicate `r`; `mu`, not `nu`), no distractors, and the gate decisions |
| `partial_observability.py` | the `gaussian_mixture` arm beats observed-only (higher test R²) by using the latent `z` |
| `distillation.py` | an output-distilled equation and a symbolic layer of hidden-unit equations |
| `graph_tabular.py` | tabular and dual scoring both find `F ≈ −k x` despite heavy-tailed noise |
| `generative_enrichment.py` | coefficients near the true 0.1 in `u_t = κ lap_u`, per arm |
| `sklearn_estimator.py` | held-out R² ≈ 1; 3-fold scores if scikit-learn is installed |

### Studies: run, interrupt, resume, report, compare

```bash
uv run srdiscovery study validate examples/studies/core_smoke.yaml
uv run srdiscovery study run examples/studies/core_smoke.yaml --output runs/try/core --max-trials 3
uv run srdiscovery study resume runs/try/core          # finishes the remaining trials only
uv run srdiscovery report runs/try/core --output runs/try/core/report
uv run srdiscovery compare runs/try/core --axis noise --a 0.0 --b 0.02 --metric rmse --target force
```

Expect the resume to skip the three completed trials, `report.html` with intervals and
paired tests, and a paired comparison on matching seeds.

### Knowledge, review and plugins

- Unit priors and LLM scores: the study snippets in the [workflows guide](workflows.md)
  (the LLM example replays a recorded fixture, so it runs offline).
- Scientist review: `srdiscovery review list runs/try/core`, then `review decide` and
  `review revise` to write a revised study.
- Plugins: `pip install -e examples/plugins/srdiscovery-example-plugin`, then
  `srdiscovery engines` lists `random_sampling` ([plugins guide](plugins.md)).

### Benchmarks

```bash
uv run srbench reproduce scimed --profile smoke --output runs/try/scimed
```

Each recipe in `benchmarks/papers/` runs the same way; `reproduction_status.json` states
what ran and what is unavailable.

## 3. Documentation website

```bash
uv run mkdocs serve          # http://127.0.0.1:8000, reloads on edits
```

Check that:

- the navigation lists Getting started, Guides, Examples, API reference and Development;
- example pages show the full scripts and API pages show signatures and docstrings;
- search finds terms such as `partial observability` or `SymbolicRegressor`;
- the light/dark toggle works and `mkdocs build --strict` reports no warnings.

## 4. Dashboard

```bash
uv run python examples/demo_runs.py --live     # builds runs/demo (1–2 min) + a live study
uv run srdiscovery board --logdir runs/demo --open
```

Go through:

1. **Run list**: a fit, six finished studies and `99-live` marked *Running*, each with a
   progress bar; the filter box narrows the list.
2. **Overview of `99-live`**: tiles, the status bar, and **Running now** curves that grow
   every few seconds without reloading (the header shows *Live*).
3. **Results by condition** on a finished study: change the metric and the group-by axis;
   click a dot to open that trial.
4. **Trials tab**: sort by a column, filter by status or text, open a row.
5. **Trial panel**: equation with **Copy LaTeX**, search convergence, the Pareto plot with
   the selected equation, candidates, metrics; a failed trial shows its traceback.
6. **Open report** on a study opens its HTML report; the moon icon switches dark mode.
7. **Docs** in the header: the documentation of the installed version, with search;
   page links such as `#/docs/tutorials/board.md` can be shared.
8. **API**: `/api/docs` lists the JSON endpoints; for example
   `curl -s localhost:6006/api/runs | python -m json.tool`.

Fits started from the command line appear live too:
`uv run srdiscovery fit examples/data/hooke.csv --target force --generations 300 --population 1500 --output runs/demo/slow-fit`.

## 5. Clean install

`tools/check_wheel.py` already installs the built wheel in a fresh environment. To try it
by hand:

```bash
uv build --package sr-ecosystem --out-dir dist
python -m venv /tmp/srd && /tmp/srd/bin/pip install "dist/$(ls dist | grep whl)[board]"
/tmp/srd/bin/srdiscovery --help && /tmp/srd/bin/srdiscovery board --logdir runs/demo
```

## Troubleshooting

- `the board needs the 'board' extra`: install with `pip install -e ".[board]"`.
- Port in use: `srdiscovery board --port 6007`.
- A run shows *Interrupted*: its process stopped without a result; `study resume` finishes it.
- Optional engines (PySR, gplearn, Feyn, …) report *unavailable* until their extra is installed.
