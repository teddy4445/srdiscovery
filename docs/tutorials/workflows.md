# Research workflows

![The six capabilities and the search engines](../assets/capabilities.png)

Each workflow runs from a study file (`workflow:`) or directly from Python; runnable
scripts are in `examples/workflows/`. All workflows share the same contracts as direct SR: search sees only training rows
and the inner validation partition; outer-test labels, reference laws and masked
variables reach only evaluation; every trial writes the standard artifact set.

| Workflow | Study key | Axes | Python entry point |
|---|---|---|---|
| Feature-group search | `workflow: feature_group_search` + `workflow_options.feature_group_search` | `knowledge` (`"10110"` or `all`) | `srdiscovery.fit_feature_groups` |
| LLM plausibility scores | `objectives:` + `objective` axis (direct workflow) | `objective` | `srdiscovery.knowledge.llm.LLMCandidatePenalty` as `evaluator=` |
| Output distillation | `workflow: output_distillation` | `teacher`, `target_mode` | `srdiscovery.distill(mode="output")` |
| Activation distillation | `workflow: activation_distillation` | — | `srdiscovery.distill(mode="activation")` |
| Partial observability | `workflow: partial_observability` + `masks:` | `observation`, `reconstruction` | `srdiscovery.fit_partial_observability` |
| Graph (table → graph) | `workflow: graph` | `representation` (`tabular`, `dual`, `graph_only`) | `srdiscovery.fit_graph` |
| Generative enrichment | `workflow: generative_enrichment` | `enrichment`, `retained_frames` | `srdiscovery.fit_enriched` |
| Closure discovery | `workflow: closure` | — | `srdiscovery.fit_closure` |
| Unit priors | `objectives: {name: {kind: units}}` + `objective` axis (direct) | `objective` | `srdiscovery.knowledge.priors.UnitPriorObjective` |

## LLM scores offline

```yaml
objectives:
  llm_replay:
    kind: llm
    provider: replay            # or "heuristic" to record with the deterministic stand-in
    fixture: tests/fixtures/llm/hooke_heuristic_replay.jsonl
    model_id: heuristic-standin
    model_revision: v1
    prompt_variant: A           # D, F, G, H need allow_answer_disclosure: true
    weight: 0.5
    on_replay_miss: error       # an offline run never goes online
matrix:
  objective: [default, llm_replay]
```

The replay arm records `model_calls`, `cache_hits`, `replay_misses` and
`model_failures`, and its candidates carry `coupling_mode: in_search`. Engines that
cannot call an expression-level objective (gplearn, PySR) refuse it unless the
engine option `rerank: true` is set, which records coupling mode `rerank`.

## Partial-observability arms

```yaml
workflow: partial_observability
masks:
  both_masses: {hidden: [m1, m2], kind: static}
matrix:
  observation: [full, both_masses]
  reconstruction: [none, gaussian_mixture]
exclude:
  - {observation: full, reconstruction: gaussian_mixture}
workflow_options:
  partial_observability:
    side_information: [v2]       # reconstructor may use it, search may not
```

## Paired statistics

```bash
uv run srdiscovery compare runs/x --axis teacher --a knn --b poly_ridge --metric rmse --target y --test wilcoxon
```

## Reconstructors and latent elimination

Reconstruction arms: `none`, `full`, `gaussian_mixture`, `gaussian_hmm`, `gated_encoder`,
`ukf`, `pinn`, or a `srdiscovery.reconstructors` plugin.

```yaml
workflow_options:
  partial_observability:
    reconstruction_options:
      ukf: {prior: {L: 1.0}, prior_std: {L: 1.0}}
      gated_encoder: {features: [theta, omega, c], steps: 300}
    latent_selection: {delta_variant: strict, reps: 2}   # or loose, or delta: 0.01
```

## Graph objective

`representation: dual` scores every candidate inside search by simulating the training
partition and combining raw error, derivative error, frozen-encoder node-embedding error
and MMD, plus optional physics regularisers. `tabular` uses the derivative (or label)
error only. The data mode comes from the generator (`graph_benchmark` sets it) or
`workflow_options.graph.mode`:

| Mode | Graph | Candidate | Simulation |
|---|---|---|---|
| `pde` | spatio-temporal (k spatial + temporal edges) | `u_t = f(u, u_x, u_xx, x, extra…)` | method of lines; extra fields interpolated in time |
| `trajectory` | temporal chain per run | `ds/dt = f(s, z)` | batched RK4 from the observed initial values; other columns teacher-forced |
| `tabular` | kNN over standardised inputs | `y = f(X)` | prediction |

```yaml
workflow: graph
matrix:
  problem: [graph/heat, graph/capacitance, graph/hooke]
  representation: [tabular, dual]
  noise_type: [all_student_t]        # also all_gaussian, all_impulsive, all_drift
  noise: [0.0, 0.02]
  train_fraction: [0.5, 1.0]         # nested subsample of training runs
workflow_options:
  graph:
    encoder_options: {architecture: gcn, hidden: 16, embedding: 8, steps: 200}
    weights_by_representation:
      dual: {raw: 1, derivative: 1, node: 0.5, mmd: 0.5, symm: 0.1, bc: 0.1, constants: 0.001}
    symmetries: [{kind: even, variable: u_x}]   # default: the problem YAML's `symmetries`
```

Test metrics add `symmetry_violation` and `bc_ic_residual` (0 = consistent) and
raw-vs-latent `compactness_*` / `silhouette_*`. Study reports write `diagnostics.csv`
and, with two numeric axes (e.g. noise × train_fraction), `landscape.csv`. Engines without
in-search or rerank support (SINDy) use the dual objective for selection only.

## Study variants and per-engine budgets

`variant` is a matrix axis for option sweeps that are not their own axis (reconstructor
hyperparameters, latent-elimination tolerance, TPOT time limits):

```yaml
matrix: {variant: [delta_0x, delta_10x]}
workflow_options:
  partial_observability:
    latent_selection: {cost: appendix, delta: 0.005}
    variants:
      delta_0x: {latent_selection: {delta: 0.0}}
      delta_10x: {latent_selection: {delta: 0.05}}
engine_options:
  gplearn: {parsimony_coefficient: 0.01, budget: {max_generations: 50, population_size: 1000}}
```

## Noise-robustness protocol

`workflow_options.partial_observability.encoder_training: clean` fits the reconstructor on the noise-free
version of the data (same samples) and freezes it; SR and latent selection are refitted
on the noisy data and test metrics use the clean target. UKF and PINN arms take
`model: <system>` naming a physics system declared with
`srdiscovery.reconstruction.physics_models.register_system` (built in: `damped_pendulum`);
the hidden quantities come from the trial's mask.

## Public tables

`srdiscovery fetch <dir-with-data_manifest.yaml> --dest data` downloads and verifies
(SHA-256) the tables a manifest lists; problems with `generator: tabular_file` read them
from `$SRDISCOVERY_DATA_DIR` (default `./data`). Trials whose table is missing are planned
as unavailable with the fetch command.

## Generative enrichment

Train runs form the generator library (fully observed); validation runs are the sparse
experiments (first, last and N − 2 seeded frames kept); test runs are never enriched.
Arms: `real_only`, `interpolation`, `generative`, `generative_physics`, `generative_only`,
`generative_physics_only`. Measured frames are restored bit-for-bit after enrichment, and
`field_nmse` on the hidden frames is reported as `field_fidelity` evidence. Physics
tracks (`heat_fourier`, `navier_stokes`, `gravity_potential`, `navier_stokes_obstacle`) use `run_generative_enrichment_track`: track-specific SR rows, a trained latent corrector plus the
track's physics projection in the `generative_physics*` arms, and `physics_validity` metrics for the
completed sequences and the ground truth.

## Unit priors

```yaml
objectives:
  units_hard: {kind: units, mode: hard}                       # violations are invalid in search
  units_soft: {kind: units, mode: soft, weight: 0.5}          # violations pay 0.5
  sigma_ok:   {kind: units, mode: hard, constant_policy: scale}   # one dimensioned root constant
matrix:
  objective: [default, units_hard, units_soft]
```

## Time limits and parallel runs

`max_trial_seconds: 600` in a study runs each trial in a worker process and records
overruns as `timed_out` with the stage reached. `srdiscovery study run ... --jobs 4` runs
trials in parallel; results are identical to a sequential run.
