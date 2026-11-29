<p align="center">
  <img src="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/srdiscovery-banner.png" alt="srdiscovery: find the equation behind your data" width="100%">
</p>

<p align="center">
  <img alt="python 3.11 | 3.12 | 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-257DE0">
  <img alt="licence MIT" src="https://img.shields.io/badge/licence-MIT-191919">
  <img alt="status beta" src="https://img.shields.io/badge/status-beta-F47230">
  <a href="https://teddy4445.github.io/srdiscovery/"><img alt="docs" src="https://img.shields.io/badge/docs-online-257DE0"></a>
  <a href="https://acml.teddylazebnik.com/"><img alt="by ACML" src="https://img.shields.io/badge/by-ACML-257DE0"></a>
</p>

# srdiscovery

A Python library for scientific symbolic regression: fit equations from data, discover
dynamical laws, and run equation-discovery studies with explicit splits, provenance,
resume and report regeneration. Developed by the
[Applied Computational Mathematics Lab (ACML)](https://acml.teddylazebnik.com/).

> Status: **beta**. Everything below runs on a CPU-only install. Features were derived
> from a set of published SR methods (see [Feature provenance](#feature-provenance));
> the library implements the *capabilities*, not the papers.

<p align="center">
  <a href="https://github.com/teddy4445/srdiscovery/blob/main/docs/assets/srdiscovery-intro.mp4"><img src="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/srdiscovery-intro-poster.png" alt="Watch the 90-second introduction" width="80%"></a><br>
  <sub><a href="https://github.com/teddy4445/srdiscovery/blob/main/docs/assets/srdiscovery-intro.mp4">Watch the 90-second introduction</a> (fit, studies, the dashboard and the docs)</sub>
</p>

## How it works

![How srdiscovery finds an equation: data, split, search, candidates, select, evidence](https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/how-it-works.png)

The search only ever sees the training and inner-validation data. The outer test split
and any reference law are used afterwards, to produce evidence about the equation you
picked.

## Install

From a clone (until the first PyPI release):

```bash
pip install -e ".[board]"                 # library + dashboard
# or, for development (library + srbench + test tools):
uv sync --all-packages --extra dev
uv run srdiscovery --help
```

The core install is CPU-only (no Julia, GPU, LLMs or downloads). Optional extras:
`board` (web dashboard and offline docs), `sympy`, `plots`, `sindy`, `gplearn`, `deap`,
`ml` (scikit-learn teachers), `automl` (TPOT/XGBoost), `feyn`, `pysr` (needs Julia),
`docs` (documentation site). A hands-on tour of every feature is in
[`docs/tutorials/try_it.md`](https://teddy4445.github.io/srdiscovery/tutorials/try_it/).

## Quickstart

```python
import srdiscovery
res = srdiscovery.fit(X, y, engine="native_gp", seed=0)      # X: array / dict / pyarrow.Table
res.best_equation, res.candidates, res.predict(X_new)
res.evaluate(X_test, y_test, reference="-(k*x)")           # reference only reaches evaluation

# one entry point per capability, all returning the same FitResult
srdiscovery.fit_feature_groups(data, target="v", feature_groups=[["d", "r"], ["mu", "nu"]])
srdiscovery.fit_partial_observability(obs, target="v1", hidden=["m1", "m2"],
                                      reconstruction="gaussian_mixture")
srdiscovery.distill(data, target="y", teacher="random_forest", target_mode="cross_fit")
srdiscovery.fit_graph(data, target="F", representation="dual")

# scikit-learn estimator (Pipeline, cross_val_score, GridSearchCV)
from srdiscovery.sklearn import SymbolicRegressor
SymbolicRegressor(budget={"max_generations": 20}).fit(X, y).predict(X_new)

manifest = srdiscovery.run_study("examples/studies/core_smoke.yaml", output_dir="runs/core")
srdiscovery.load_run("runs/core"); srdiscovery.generate_report("runs/core")
```

`data` may be a mapping of columns, a `pandas.DataFrame`, a `pyarrow.Table` or an
`ObservationSet` (`ObservationSet.from_columns` / `from_csv`).

![srdiscovery fit on the Hooke's-law example](https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/terminal.png)

```bash
# Direct SR: fit, save archive + selected equation, evidence on the outer test split
uv run srdiscovery fit examples/data/hooke.csv --target force --engine native_gp --seed 11 --output runs/hooke
uv run srdiscovery evaluate runs/hooke --data examples/data/hooke_heldout.csv --reference="-(k*x)"
uv run srdiscovery report runs/hooke --output runs/hooke/report

# Dynamical SR: ODE right-hand side from trajectories with a grouped (per-trajectory) split
uv run srdiscovery fit-dynamics examples/data/sho.csv --states x,v --time t --group-column group_id \
    --operators add,sub,mul --max-depth 3 --seed 11 --output runs/sho

# Studies: validate, run (parallel), interrupt/resume, report (Markdown + interactive HTML)
uv run srdiscovery study validate examples/studies/core_smoke.yaml
uv run srdiscovery study run examples/studies/core_smoke.yaml --output runs/core --jobs 4
uv run srdiscovery study resume runs/core
uv run srdiscovery report runs/core --output runs/core/report
uv run srdiscovery compare runs/core --axis noise --a 0.0 --b 0.02 --metric rmse --target force

# Scientist review: accept/reject candidates, add unit priors, write a revised study
uv run srdiscovery review decide runs/core --trial <trial_id> --reject 0 --note "offset term"
uv run srdiscovery review revise runs/core --unit k=N/m --unit x=m --output study_rev1.yaml
```

### Dashboard

```bash
pip install "srdiscovery[board]"
srdiscovery board --logdir runs          # http://localhost:6006
```

A self-hosted web dashboard (like TensorBoard) for every study and fit below a
directory: progress, live search convergence of running trials, results by condition,
a sortable trial table, per-trial equations, Pareto fronts and metrics, and the full
documentation (guides, examples, API reference, search) for the installed version. See
[the dashboard guide](https://teddy4445.github.io/srdiscovery/tutorials/board/).

![srdiscovery board: the run overview](https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/board-overview.png)

Tutorials: [quickstart](https://teddy4445.github.io/srdiscovery/tutorials/quickstart/),
[workflows](https://teddy4445.github.io/srdiscovery/tutorials/workflows/), [plugins and extensions](https://teddy4445.github.io/srdiscovery/tutorials/plugins/).
Runnable examples for every capability: [`examples/workflows/`](https://github.com/teddy4445/srdiscovery/tree/main/examples/workflows).
Documentation site: **https://teddy4445.github.io/srdiscovery/** (build it locally with `uv sync --extra docs && uv run mkdocs serve`).

## Features

![The six capabilities and the search engines](https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/capabilities.png)

**Search engines** (`srdiscovery engines`): native GP, Las Vegas full-binary-tree
search, EQL (equation learner), PINN-SR (network + sparse library), and adapters for
SINDy, gplearn, DEAP, PySR, Feyn (QLattice), GP-GOMEA and AI Feynman. All return
candidates in one expression AST with exact export.

**Equation forms**: explicit maps, ODE / delay / discrete-map right-hand sides and 1-D
PDEs (derivative estimation, grouped splits, rollout evidence).

**Workflows** (`workflow:` in a study):

| Workflow (Python function) | Capability |
|---|---|
| `direct` / `dynamics` (`fit`, `fit_dynamics`) | plain SR on tables / trajectories |
| `feature_group_search` (`fit_feature_groups`) | grouped feature selection, AutoML surrogate + enrichment, consensus-gated repeated SR, Las Vegas fallback, configurable losses |
| `partial_observability` (`fit_partial_observability`) | masked (hidden) variables, latent reconstruction (GMM, HMM, UKF, PINN, gated encoder), greedy latent elimination, support/query protocol |
| `output_distillation` / `activation_distillation` (`distill`) | SR students of teacher models (in-sample or cross-fitted targets; hidden-layer activations) |
| `graph` (`fit_graph`) | tabular, dual (tabular + graph) or graph-only scoring with a graph autoencoder and physics regularisers |
| `generative_enrichment` (`fit_enriched`) | fill sparse spatio-temporal observations with a latent generator ± physics correction before SR |
| `closure` (`fit_closure`) | discover a closure term inside a known motion equation (event pipelines) |

**Knowledge**: unit priors (hard / soft), LLM plausibility scores (offline replay,
heuristic stand-in, Hugging Face models) as in-search objectives or re-ranking, scientist
review loop.

**Studies**: YAML matrix over problems, engines, noise, workflows and arms; paired data
draws; atomic trial artifacts with hashes; resume; timeouts; bootstrap intervals and
Holm-corrected paired tests; HTML reports.

## Results

Equations recovered by the library on the bundled examples and smoke studies (values from
the actual runs; reproduce them with `examples/demo_runs.py` and `srbench verify-smoke`):

![Laws recovered from data](https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/fig-gallery.png)

<table><tr>
<td width="50%"><img src="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/fig-hooke.png" alt="Hooke's law: data and the recovered line"></td>
<td width="50%"><img src="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/fig-oscillator.png" alt="Oscillator phase portrait: held-out trajectories and rollouts"></td>
</tr><tr>
<td colspan="2" align="center"><img src="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/fig-pareto.png" alt="Pareto front of complexity against validation error" width="60%"></td>
</tr></table>
<sub>The three charts are illustrations of the kind of output the library produces; the
equations and scores shown come from real runs, the plotted points are schematic.</sub>

## Principles

- Search sees only `SearchProblem` (training data, inner validation, grammar, priors).
  Outer-test labels and reference laws travel only in `EvaluationContext`.
- Trajectories and events default to grouped splits; split membership is stored
  before any trial runs, and paired arms reuse the same data draw and split.
- Label error, derivative fit, rollout accuracy, structural recovery and cost are
  separate evidence fields with scope, split, reference source and grouping unit.
- Every trial writes atomically; a completion marker is published last; resume
  verifies artifact hashes and code/dependency fingerprints.

## Extending

![Architecture: the library, the separate srbench package and plugin entry points](https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/architecture.png)

Engines and reconstructors are entry-point plugins (`srdiscovery.engines`,
`srdiscovery.reconstructors`). Whole packages of data generators, problem catalogs,
physics systems, prompt templates and reply parsers register through the
`srdiscovery.extensions` entry point. See [plugins](https://teddy4445.github.io/srdiscovery/tutorials/plugins/).

## Benchmarks (`srbench`, separate package)

`benchmarks/` is a uv workspace member, `srbench`, that depends on the library (the
library never imports it). It holds the paper-specific generators and problems, study
recipes that exercise each capability on the settings of the papers it came from, the
golden smoke check and the audit tooling:

```bash
uv sync --all-packages --extra dev
uv run srbench reproduce benchmarks/papers/scimed --profile smoke --output runs/scimed
uv run srbench verify-smoke --strict
```

See [`benchmarks/README.md`](https://github.com/teddy4445/srdiscovery/blob/main/benchmarks/README.md).

## Feature provenance

Which paper motivated which feature, and how far each capability has been checked
against its source, is tracked in
[`benchmarks/docs/paper_coverage_audit.md`](https://github.com/teddy4445/srdiscovery/blob/main/benchmarks/docs/paper_coverage_audit.md)
and [`benchmarks/docs/status.md`](https://github.com/teddy4445/srdiscovery/blob/main/benchmarks/docs/status.md).

## Layout

`src/srdiscovery/` (library, typed: `py.typed`), `src/srdiscovery/systems/problems/`
(generic problem catalog), `schemas/` (JSON schemas), `examples/` (scripts per
capability, studies, example plugin), `mkdocs.yml` (documentation site),
`tests/` (library tests), `docs/` (tutorials, development notes; logo, figures and the
intro video in `docs/assets/`), `benchmarks/`
(`srbench`).

Licence: MIT (see `LICENSE`). Paper PDFs, data and third-party engines keep their own licences.

## Credits

<a href="https://acml.teddylazebnik.com/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/acml-logo-white.svg?sanitize=true">
    <img src="https://raw.githubusercontent.com/teddy4445/srdiscovery/main/docs/assets/acml-logo.svg?sanitize=true" alt="Applied Computational Mathematics Lab" width="160">
  </picture>
</a>

srdiscovery is developed and maintained by the
**[Applied Computational Mathematics Lab (ACML)](https://acml.teddylazebnik.com/)**.
Third-party code and engines are acknowledged in
[`THIRD_PARTY_NOTICES.md`](https://github.com/teddy4445/srdiscovery/blob/main/THIRD_PARTY_NOTICES.md); to cite the software, see
[`CITATION.cff`](https://github.com/teddy4445/srdiscovery/blob/main/CITATION.cff).
