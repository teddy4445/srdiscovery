# srbench — paper benchmarks for `srdiscovery`

`srbench` is a separate package in this repository (uv workspace member). It depends on
the `srdiscovery` library; the library never imports it. Its purpose is to exercise
library capabilities on the settings of the papers they were learned from and to keep
regression evidence. Nothing here is needed to use the library.

| Contents | Where |
|---|---|
| Paper-specific data generators (closure family, SciMED experiments, LLM-SR systems, graph systems, partial-observability systems, enrichment tracks, obstacle flow) | `srbench/generators/` |
| Problem catalog for those generators (`scimed/*`, `llm_sr/*`, `ried/*`, `graph/*`, `diffusion/*`, `tabular/*`, …) | `srbench/problems/` |
| Declared physics systems for model-based reconstruction (`ried_pendulum`, `ried_ball_drop`) | `srbench/physics.py` |
| Bug-compatible shims of original code (LLM-SR prompt `original-v1`, reply format `original`, original tree distance) | `srbench/compat/` |
| Study recipes per paper (`smoke.yaml`, `study.yaml`, notes, data manifests) | `papers/<recipe>/` |
| Cross-capability suites (`cross_paper`, `misleading_priors`) | `srbench/suites/` |
| Golden smoke values and benchmark tests | `tests/` |
| Audit checks, fixture recording, recipe bootstrap, representative-mask tool | `tools/` |
| Feature provenance: paper inventory, coverage audit, status, pending inputs, audit evidence | `docs/` |

Everything is registered with the library through the `srdiscovery.extensions` entry
point (`srbench/extension.py`), so once `srbench` is installed, studies can name its
generators, problems, physics systems and prompt versions directly.

## Install and run

```bash
uv sync --all-packages --extra dev           # library + srbench
uv run srbench reproduce scimed --profile smoke --output runs/scimed     # or a recipe path
uv run srbench reproduce benchmarks/papers/ried --profile reference --output runs/ried
uv run srbench verify-smoke --strict         # every runnable smoke recipe vs tests/golden
uv run srbench verify-smoke --update --recipe ried   # re-record one recipe's golden values
uv run srdiscovery fetch benchmarks/papers/boosting_distillation --dest data
uv run pytest benchmarks/tests
uv run python benchmarks/tools/audit_checks.py --out benchmarks/docs/audit_evidence/audit_checks.json
```

Profiles: `smoke` (`smoke.yaml`, minutes on CPU), `reference` and `paper` (`study.yaml`,
paper-scale budgets and seeds; `reference` applies the recipe's reduced overrides).

## Paper → capability map

| Recipe | Library capability |
|---|---|
| `scimed` | `feature_group_search` workflow, Las Vegas engine, losses `mse_mae_max` / `mixed_norm`, gate `t_test_or_consensus` |
| `llm_guided_sr` | LLM plausibility objective (`kind: llm`), offline replay, expression-tree distance |
| `boosting_distillation` | `output_distillation`, Feyn engine, TPOT/XGBoost teacher, `tabular_file` data |
| `hidden_layer_distillation` | `activation_distillation` |
| `ried` | `partial_observability` workflow, reconstructors, latent elimination, support/query protocol |
| `graph_spatiotemporal_sr` | `graph` workflow, graph autoencoder (`architecture: gcn`), physics regularisers, EQL and PINN-SR engines |
| `physics_diffusion_enrichment` | `generative_enrichment` workflow and physics tracks |
| `particle_interface_closure` | `closure` workflow, event pipeline |

## Recipe options that use the compatibility shims

### SciMED (original-code rules)

```yaml
workflow: feature_group_search
matrix: {problem: [scimed/exp_a, scimed/exp_c], noise: [0.02], noise_type: [target, inputs]}
workflow_options:
  feature_group_search:
    gate_rule: t_test_or_consensus        # LV if mean t-test p < 0.8 or < 60% structural consensus
    loss: mse_mae_max           # MSE + MAE + max(y - y_pred)
    ga_parsimony: [0.01, 0.025]      # grid, best on validation
    automl: {model: tpot, options: {max_time_mins: 15}}   # needs the automl extra
    lv: {mode: fallback, enumeration: exhaustive, size_range: [5, 7, 11]}
    feature_groups: from_generator   # use the generator's groups (exp. B, E)
```

`benchmarks/papers/scimed/study.yaml` runs the paper's Table 3 (with GP-GOMEA and AI Feynman as
optional engines), experiment F and experiment G; `--profile reference` is a 5-seed
version. Study reports list the most repeated selected structure per condition.

### LLM-guided SR (original prompt)

```yaml
matrix: {problem: [llm_sr/ball_drop, llm_sr/shm, llm_sr/wave], noise: [0.01],
         noise_type: [target, inputs_gaussian, inputs_biased], objective: [default, mistral]}
objectives:
  mistral:
    kind: llm
    provider: transformers          # or heuristic (stand-in) / replay (offline fixture)
    model_id: mistral               # preset -> mistralai/Mistral-7B-Instruct-v0.3
    model_revision: <commit>        # pin it
    load_in_4bit: true
    prompt_version: original-v1     # verbatim prompt of the original code
    prompt_variant: A               # B, C, E add context; D, F, G, H disclose the answer
    reply_format: original          # last list, clipped, 0.5 fallback (counted)
    columns: from_generator
    experiment: from_generator
    weight: 0.333
```

Structure evaluations report `expression_tree_distance` (0 = identical structure).
