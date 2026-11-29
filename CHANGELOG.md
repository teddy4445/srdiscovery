# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased] — 0.1.0

First public release of `srdiscovery`, a library for scientific symbolic regression and
equation discovery, and of `srbench`, the separate benchmark package that exercises its
capabilities on the settings of the papers they were learned from.

### Core

- Typed expression AST with protected operators and exact exports (JSON, LaTeX, Python,
  SymPy); equation models and systems with stable coefficient IDs.
- Observations with lineage, roles and units; split plans (random rows, grouped by
  trajectory or event) stored before any search; `ObservationSet.from_columns` and
  `from_csv`.
- Native genetic programming with linear-scaling coefficient fitting, a Pareto archive and
  in-search objectives; Las Vegas full-binary-tree search; EQL (equation learner); PINN-SR
  (network + sparse library fitted jointly).
- Adapters: SINDy (with a function library), gplearn (exact operator semantics), DEAP,
  PySR, Feyn (QLattice), GP-GOMEA and AI Feynman. Engines report their coupling mode
  (`in_search`, `rerank`, `native_fit`) and pass shared contract tests.
- Dynamics: ODE, delay, discrete-map and 1-D PDE right-hand sides; derivative estimation;
  rollout evidence and calibration.
- Evidence records keep label error, derivative fit, rollout accuracy, structure recovery
  and cost separate, each with scope, split and reference source; reference laws reach
  evaluation only.

### Capabilities

- `feature_group_search`: grouped feature selection, AutoML surrogate and enrichment,
  consensus-gated repeated SR, Las Vegas fallback, configurable losses and gates.
- `partial_observability`: masked variables, latent reconstruction (Gaussian mixture,
  Gaussian HMM, UKF and PINN with declared physics systems, gated static/dynamic
  encoder), greedy latent elimination, support/query protocol, noise-robustness protocol.
- `output_distillation` and `activation_distillation`: SR students of teacher models
  (k-NN, ridge, MLP, random forest, XGBoost, TPOT), in-sample or cross-fitted targets,
  frozen symbolic layers, response surfaces.
- `graph`: tabular, dual (tabular + graph) and graph-only scoring with a graph
  autoencoder, symmetry / boundary / sparsity regularisers, physical-consistency and
  latent-geometry diagnostics.
- `generative_enrichment`: sparse spatio-temporal fields completed by interpolation or a
  latent generator with physics correction before SR; physics tracks (heat,
  Navier–Stokes, gravity potential, obstacle flow).
- `closure`: closure terms inside a known motion equation, with event pipelines,
  penalties, admissibility and calibration.
- Unit priors (hard and soft) and LLM plausibility scores (offline replay, heuristic
  stand-in, Hugging Face models) as in-search objectives or re-ranking.

### Python API

- `fit`, `fit_observations`, `fit_dynamics` and one function per capability:
  `fit_feature_groups`, `fit_partial_observability`, `distill`, `fit_graph`,
  `fit_enriched`, `fit_closure` — all returning `FitResult` (`predict`, `evaluate`,
  `simulate`, `save`, `to_latex`, `to_sympy`, `details`).
- `srdiscovery.sklearn.SymbolicRegressor`, a scikit-learn compatible estimator.
- Typed package (`py.typed`).

### Studies

- YAML studies over problems, engines, noise models, workflows and arms; paired data
  draws; atomic per-trial artifacts with hashes; verified resume; timeouts; parallel
  workers; free-form profiles; variant axes; per-engine budgets.
- Reports with bootstrap intervals, Holm-corrected paired tests and budget ratios;
  self-contained HTML reports; `srdiscovery compare`; scientist review loop
  (`srdiscovery review`).
- Dataset manifests with SHA-256 verification (`srdiscovery fetch`).

### Dashboard

- `srdiscovery board --logdir runs`: a self-hosted web dashboard (FastAPI, plain
  JavaScript, Tailwind CSS) for every study and fit below a directory: progress, live
  search convergence, results by condition, a trial table, per-trial equations, Pareto
  fronts and metrics, and the full documentation of the installed version.
- `srdiscovery.progress`: live `events.jsonl` progress events written by studies and fits.

### Extensibility

- Entry-point plugins for engines and reconstructors with contract checks
  (`srdiscovery.testing`) and an example plugin package.
- `srdiscovery.extensions` entry point for packages that add generators, problem
  catalogs, physics systems, prompt templates and reply parsers.

### Benchmarks (`srbench`)

- Paper recipes, generators, problems and compatibility shims for eight papers, golden
  smoke values (`srbench verify-smoke`), audit checks and a feature-provenance record
  (`benchmarks/docs/`).

### Documentation and branding

- Logo, favicon, README banner and social preview; illustrations of the pipeline,
  capabilities and architecture, and result figures, used in the README, the
  documentation site and the board's built-in docs.
- A 90-second introduction video (website and GitHub only; not shipped in the wheel).
- Documentation site published to GitHub Pages by `.github/workflows/docs.yml`
  (https://teddy4445.github.io/srdiscovery/); the distribution is named `srdiscovery`
  (`pip install srdiscovery`), matching the import name and the repository.
- Credits for the Applied Computational Mathematics Lab (ACML,
  https://acml.teddylazebnik.com/) in the README, a Credits page, the site footer and
  the board's sidebars.

### Deprecated

- Paper-derived names (`scimed`, `ried`, `diffusion`, `symbolic_pinn`, `ldm`,
  `physldm`, `reference_code`, `scimed_reference`, `scimed_robust`,
  `architecture: paper`, `section_3.5`, `appendix_reference_code`,
  `reconstructed-v1`) are accepted with a `FutureWarning` and will be removed in 0.2.
