# Capability status and feature provenance

How far each library capability has been checked against the paper it was learned
from. Paper recipes, generators and paper-specific tests live in `benchmarks/`
(`srbench`); file names below refer to that package unless they start with `src/` or
`tests/`.

Last updated: 2026-11-29. Status moves only with test or run evidence.
Implementation: **missing / partial / demonstrated**. Reproduction: **unrun / smoke
passed / full run completed / verified against published outputs**. The item-level
audit is [`paper_coverage_audit.md`](paper_coverage_audit.md); mechanism evidence from
`benchmarks/tools/audit_checks.py` is in `audit_evidence/audit_checks.json` (20/20 checks pass,
run in the integration environment with gplearn, DEAP, PySINDy and scikit-learn).

## Capability status

| Area | Scope | Implementation | Evidence | Open items |
|---|---|---|---|---|
| Packaging and CI | Package, CLI, extras, schemas, CI, inventory, paper dirs | demonstrated (local) | clean suite on Python 3.11, 3.12, 3.13; MIT licence; `verify-smoke` golden values | first GitHub Actions run pending |
| Core SR and studies | Expressions, native GP, Hooke, SHO, runner | demonstrated | audit rows C1–C20 (15 demonstrated, 5 partial) | Integral equations; profile-likelihood identifiability |
| Dynamics simulators | Delay, discrete-map, PDE simulation | **demonstrated** | `tests/unit/test_discrete_pde.py` (12) | Integral equations; 2-D PDE simulator (2-D heat is generated exactly, not simulated) |
| Feature-group search | after SciMED | **demonstrated** (9 of 11 audit items) | `test_scimed.py` (6), `test_scimed_original.py` (16); reference tests: exp. A recovered on 3/3 seeds, exp. B recovered through feature groups; trimmed table-3 run: SciMED 2/2 vs direct SR 0/2 on exp. A | AI Feynman / GP-GOMEA real runs (not installed in CI); 20-seed paper runs not executed |
| LLM plausibility scores | after LLM-guided SR | **demonstrated** (10 of 12 audit items; stand-in provider) | `test_llm.py`, `test_llm_original.py` (16); smoke on free fall with the original prompt: replay arm 0 model calls | No real LLM run (not run yet; Llama 2 gated); 25-seed runs not executed |
| Output distillation | Boosting (output) distillation | **demonstrated** (6 of 8 audit items) | `test_distillation.py`, `test_distillation_paper.py` (13); smoke 4/4 with response surfaces; live Feyn and TPOT-XGBoost runs in the integration env | Wildfire + 8 Kaggle/UCI tables not yet obtained; PySR; 50-split runs not executed |
| Activation distillation | NN activation distillation | **demonstrated** (6 of 8 audit items) | same files; smoke 1/1 | 17 of 20 tables not yet obtained (OpenML, Materials Benchmark); PySR; 10-split runs not executed |
| Partial observability | paper systems, masks, GMM/HMM, UKF/PINN on declared physics, gated encoder, appendix-cost elimination, noise protocol, representative masks | **demonstrated** (13 of 15 audit items) | `test_ried_paper.py` (19), `test_reconstructors.py` (7); smoke 8/8 (ball drop); reference tests: UKF closes the pendulum gap; UKF beats observed-only on the paper ball drop averaged over 3 seeds (0.577 vs 0.476 R²) | GRU encoder (torch); PySR; paper-scale runs not executed |
| Closure discovery | fixture, events, closure search, penalties, admissibility, calibration, Abaid baseline | **partial** | `test_closure_fixture.py` (4), `test_new_workflows.py::test_closure_*`; smoke 1/1 | At smoke and reference budgets the selected closure rolls out **worse** than the calibrated Abaid baseline (reference test xfail); restricted measured data |
| Graph-regularised SR | builder, paper-architecture GCN, dual objective with symmetry/BC/IC/λ0 terms for tabular, trajectory and PDE data, ten systems, noise families, `train_fraction`, landscapes, diagnostics | **demonstrated** (10 of 12 audit items) | `test_graphs.py` (5), `test_graph_general.py` (31); smoke 24/24; reference Table-3 run (native GP, 3 seeds, 60 trials) below | Four paper engines unidentified; dual arm shows no recovery gain over tabular at the reference budget; Burgers not recovered (xfail); paper-scale runs not executed |
| Generative enrichment | three paper tracks, multi-channel generator, trained latent corrector + physics projection, physical-validity metrics, six arms, checkpoints | **demonstrated (CPU)** (8 of 11 audit items) | `test_enrichment.py` (19), `test_diffusion_tracks.py` (8); smoke 6/6 (heat 2-D, Navier–Stokes) | 3-D VAE / U-Net / residual network (torch/GPU); obstacle flow; at CPU scale interpolation beats the LDM on field NMSE |
| Release | parity / release | partial | golden smoke values identical on 3.11 and 3.13 (`--strict`); push script; CITATION.cff | First push, first green CI, Zenodo |

## Paper workflows (implementation vs reproduction)

| Recipe | Implementation | Reproduction | Audit items d / p / m | Blockers (exact) |
|---|---|---|---|---|
| `scimed` | partial (all components; comparison engines unavailable) | smoke passed | 9 / 2 / 0 | AI-Feynman, GP-GOMEA not installed in CI; exp. E generator reconstructed; paper-scale runs not executed |
| `llm_guided_sr` | partial (all components; LLMs not run yet) | smoke passed | 10 / 2 / 0 | 7B weights (not run yet) + GPU; PySR/Julia |
| `graph_spatiotemporal_sr` | partial (all components; 4 comparison engines unidentified) | smoke passed; reference Table 3 (native GP) run | 10 / 2 / 0 | code/data on request; EQL, DSR, Symbolic PINN, FLEXPDE-SR unidentified; PySR/Julia |
| `ried` | partial (all components; GRU encoder is a CPU stand-in) | smoke passed | 13 / 2 / 0 | supplementary code; torch GRU; PySR/Julia |
| `physics_diffusion_enrichment` | partial (all three tracks; CPU generative stand-ins) | smoke passed | 8 / 3 / 0 | torch + GPU; PGDM commit/checkpoints; obstacle flow |
| `particle_interface_closure` | partial (mechanism; selection open) | smoke passed (synthetic) | 7 / 4 / 1 | **restricted measured data**; closure selection vs baseline |
| `boosting_distillation` | partial (all components; 2 of 11 tables reachable) | smoke passed | 6 / 2 / 0 | code on request; wildfire + Kaggle/UCI tables; PySR/Julia |
| `hidden_layer_distillation` | partial (all components; 3 of 20 tables reachable) | smoke passed | 6 / 2 / 0 | OpenML/Materials Benchmark tables; PySR/Julia |

## Acceptance evidence (2026-11-29, Linux x86_64)

| Command | Result |
|---|---|
| `uv sync --all-packages --extra dev --locked` | OK; `uv.lock` pins one numeric stack (numpy 2.4.6 / scipy 1.17.1) for every supported Python |
| `uv run pytest -q tests` (library; also with `SRDISCOVERY_NO_EXTENSIONS=1`) | 238 passed, 9 skipped (optional extras) |
| `uv run pytest -q benchmarks/tests` | 119 passed, 15 skipped (optional extras, reference profile) |
| integration env (`dev, sindy, gplearn, deap, ml, plots, automl, feyn`) | library 240 passed; benchmarks 122 passed |
| `pytest -m reference --run-reference` | partial-observability UKF, graph heat, graph SHO and Beer–Lambert among distractors, UKF on the ball drop, enrichment N = 2: pass. Burgers and closure-vs-baseline: xfail (documented) |
| `uv run ruff check .`, `uv run mypy` | clean |
| `uv run srbench verify-smoke --strict` | 8/8 recipes match `benchmarks/tests/golden/smoke_metrics.json` on Python 3.13 and 3.11 |
| `uv run srbench reproduce benchmarks/papers/<p> --profile smoke` | all eight: exit 0, `completed` |
| `uv run python benchmarks/tools/audit_checks.py` | 20/20 pass (integration env) |
| `uv run python tools/check_wheel.py` | wheel and sdist contain only the library; installed wheel fits and renders its docs |
| `benchmarks/srbench/suites/cross_paper.yaml` (`--jobs 4`) | 27/27 trials completed |
| `benchmarks/srbench/suites/misleading_priors.yaml` | 36 completed, 9 failed by design (hard misleading priors leave no admissible candidate) |

### Smoke results (mechanism checks, not reproductions)

| Recipe | Arms | Observed (test split) |
|---|---|---|
| scimed (exp. E, 2,000 samples) | knowledge 00000 vs 11111 | R² 0.937 vs 0.830; neither recovered `0.125 h1 h2 h3² h4²` at smoke budget (the session-3 smoke used the old reconstructed Stokes generator) |
| llm_guided_sr (free fall, original prompt, stand-in scores) | default vs llm_replay | default recovers `v = 4.43·sqrt(h)` (√(2g) = 4.429); the stand-in-scored arm selects `11.75 + 0.352·h`; 0 model calls offline. The stand-in is not an LLM |
| ried (paper ball drop, Cd hidden, 0 and 5% noise) | full / observed-only / UKF / gated encoder | mechanism only at smoke budget (10 x 100); latent elimination keeps the UKF Cd estimate at 0% noise; see the reference test for the averaged comparison |
| graph_spatiotemporal_sr (hooke / capacitance / heat, Student-t noise, 2 levels × 2 train fractions) | tabular vs dual | heat: both arms recover `0.10·u_xx` (noise-free) and `0.097·u_xx` (noisy) in all 8 cells; hooke recovered in 5/8 (full-data cells select `−48·x` / `−54·x`); capacitance recovered `i/C` in 3/4 noise-free cells, 0/4 with Student-t noise |
| physics_diffusion_enrichment (heat 2-D, N = 4) | real-only / interpolation / PhysLDM | test NMSE 0.0062 / 0.018 / 0.0041; fitted κ 0.093 / 0.087 / 0.094 (true 0.1) (unchanged) |
| physics_diffusion_enrichment (Navier–Stokes 16², N = 4) | real-only / interpolation / PhysLDM | no arm recovers the v-momentum law at the smoke budget; PhysLDM frames divergence-free |
| particle_interface_closure (synthetic family) | discovered vs Abaid baseline | selected `−0.756·Δρ`; rollout RMSE 0.0106 vs 0.0039 m; event-class agreement 0 vs 1: the baseline wins at this budget |
| boosting_distillation (Friedman #1, k-NN teacher) | in-sample vs cross-fit, 2 seeds | paired comparison via `srdiscovery compare` |
| hidden_layer_distillation (Friedman #1, 6×4 MLP) | symbolic layer vs direct SR vs teacher | R² 0.579 vs 0.400 vs 0.755 |

### Reference run: PhysLDM sparsity slice

`study.yaml` study `sparsity`, profile `reference` (40 runs per track, native GP, 2 seeds),
restricted to the heat-Fourier and Navier–Stokes tracks, N ∈ {2, 4}, arms real-only / LDM /
PhysLDM: 24 trials, all completed (`--jobs 2`, about 4 min).

| Track | N | Real only: test R², recovered | LDM | PhysLDM | Hidden-frame field NMSE (LDM / PhysLDM) |
|---|---|---|---|---|---|
| Heat (q_x = −k ∂T/∂x) | 2 | 0.993–0.996, 1/2 | 0.990–0.993, 1/2 | 0.989–0.993, 1/2 | 0.037 / 0.037 |
| Heat | 4 | 0.993–0.996, 0/2 | 0.993–0.995, 2/2 | 0.993–0.995, 1/2 | 0.019 / 0.019 |
| Navier–Stokes (∂t v) | 2 | 0.94–0.97, 0/2 | ≈ 0, 0/2 | ≈ 0, 0/2 | 0.011 / 0.015 |
| Navier–Stokes | 4 | −0.00 and 0.97, 0/2 | ≈ 0, 0/2 | ≈ 0, 0/2 | 0.010 / 0.013 |

Heat: the generated frames support Fourier's law as well as the real frames (the law is
frame-local). Navier–Stokes: the paper reports PhysLDM as the best arm at N = 2 and 4; here
the generated arms fail because ∂t v is about 10× smaller than the fields, so a 1% field
error in generated frames swamps the finite-difference time derivative (the projection
keeps PhysLDM frames exactly divergence-free, but that does not fix ∂t v). Not a
reproduction (CPU stand-ins, 16–32² grids, 2 seeds).

### Reference run: table-to-graph Table 3

`study.yaml` study `table3`, profile `reference`, engine native GP only, 1% Gaussian noise
on inputs, target and states, 3 seeds, 60 trials, all completed (`--jobs 2`, about 10 min).
Structure recovered (seeds), tabular → dual:

| System | Tabular | Dual | Note |
|---|---|---|---|
| Hooke | 3/3 | 3/3 | |
| Stefan–Boltzmann | 2/3 | 2/3 | |
| SHO (dv/dt) | 3/3 | 3/3 | |
| Beer–Lambert (dI/dl) | 3/3 | 3/3 | |
| Capacitance (dV/dt) | 3/3 | 2/3 | dual seed 1 selects `2.03 − 0.72·C` |
| Heat | 0/3 | 0/3 | `0.070–0.075·u_xx` found in 3 of 6 trials; coefficient outside the 5% tolerance (noisy stencils) |
| Delayed logistic | 0/3 | 0/3 | tabular finds `≈ x(1 − x_lag)` plus a small intercept |
| Forced Duffing, Burgers, Mackey–Glass | 0/3 | 0/3 | |
| **Total** | **14/30** | **13/30** | dual 8.5× slower (median paired runtime ratio) |

At this budget the dual representation gives **no recovery gain** over the tabular
objective; the paper reports gains for every engine. Latent compactness is lower than raw
compactness for every system except Burgers and heat (`diagnostics.csv`), the direction
the paper's Table 4 reports. Not a reproduction (reduced K, 3 seeds, one engine).

## Engines and coupling modes

| Engine | Install | Coupling | Export semantics | Verified by |
|---|---|---|---|---|
| `native_gp` | core | native_fit, in_search | registry operators | unit + contract tests |
| `las_vegas` | core | native_fit, in_search | registry operators | `test_las_vegas_sampling_policy_and_constraints` |
| `deap` | `--extra deap` | native_fit, in_search | same NumPy primitives (parity < 1e-12) | `test_deap_is_deterministic_and_couples_in_search` |
| `gplearn` | `--extra gplearn` | native_fit, rerank | `gp_div`/`gp_log`/`gp_inv` (0.001 threshold), `psqrt` | `test_gplearn_operator_semantics_are_exact` (denominators in (1e-10, 1e-3)) |
| `pysr` | `--extra pysr` + Julia | native_fit, rerank | unprotected `div`/`log`/`sqrt` via SymPy | fake-backend test only; needs Julia (CI `integrations/pysr` job) |
| plugins | entry points `srdiscovery.engines`, `srdiscovery.reconstructors` | engine-defined | must pass `srdiscovery.testing` contracts | `tests/contracts/test_example_plugin.py` (example package in `examples/plugins/`) |

All explicit-map engines also serve `discrete_map`, `delay` and `pde_rhs` problems, which
the workflows reduce to explicit regression targets.
| `sindy` | `--extra sindy` | native_fit | polynomial terms | contract test (parity < 1e-9) |

## Known limitations and deviations

- LLM replay keys use constants at the 6 significant digits shown in prompts. A replay
  fixture is valid only for the numeric stack it was recorded with; `uv.lock` pins one
  stack across Python versions. Re-record with `tools/record_llm_fixture.py` after
  search changes (misses fail loudly).
- Interpolating teachers (distance-weighted k-NN, deep trees) reproduce training labels
  in-sample; output distillation reports `train_targets_identical_to_labels` and flags
  `degenerate_teacher_targets`. The smoke recipe uses uniform k-NN weights.
- SciMED experiments A–D use generators ported from the original repository
  (`papers/scimed/original_code.md`); experiment E and the collision, pendulum and
  particle–interface generators are reconstructions.
- SciMED's reference-code t-test gate compares means only, so it rarely fails once an
  equation has an intercept; the consensus gate is what usually triggers Las Vegas.
- Benchmark generators live in `src/srdiscovery/benchmarks/generators.py` (installed
  with the package); YAMLs in `benchmarks/problems/` reference them by ID.
- CPU reference networks (graph autoencoder, gated encoder, PINN, diffusion denoiser)
  use `autograd`; PyTorch versions are planned. The diffusion VAE is
  replaced by PCA and the trained residual corrector by an optimisation-based projection.
- Unit priors default to dimensionless constants; `constant_policy: scale` admits one
  dimensioned root constant (needed for Stefan–Boltzmann), at the cost of no longer
  checking the target's units.
- Closure: the lowest-complexity admissible candidate is selected, as in the paper; on
  the synthetic family this currently picks laws that roll out worse than the calibrated
  Abaid baseline. Open (reference test xfail).
- Burgers (graph): native GP settles on the `−c·u` local optimum at the reference
  budget. Open (reference test xfail).
- Table to graph: integral laws are searched in derivative form, the forced-Duffing drive
  is a measured input and delay lags are teacher-forced (see
  `papers/graph_spatiotemporal_sr/README.md`). SINDy cannot take the dual objective in
  search; the graph workflow then uses it for validation selection only and records
  `graph_coupling: selection_only`. PDE rollouts inside the objective stop after 20,000
  RHS evaluations (`budget_exceeded`) so stiff candidates cannot stall a search.
- Worker processes (`--jobs`, `max_trial_seconds`) use `forkserver`; the content cache
  is per process.
- Pending external inputs (original code, restricted data, model weights):
  `pending_inputs.md`.
