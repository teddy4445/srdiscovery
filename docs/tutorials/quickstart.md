# Quickstart: direct and dynamical SR

## 1. Hooke's law (direct SR)

`examples/data/hooke.csv` holds 200 springs: spring constant `k` (N/m), displacement
`x` (m), a distractor `mass` (kg) and the restoring force `force` (N, 1% noise). It
was produced with `srdiscovery generate algebraic/hooke --seed 7 --noise 0.01`.

```bash
uv run srdiscovery fit examples/data/hooke.csv --target force --engine native_gp --seed 11 --output runs/hooke
```

![Output of srdiscovery fit on the Hooke's-law example](../assets/terminal.png)

The command splits rows 60/20/20 (train/validation/test) with the seed, fits candidate
equations on train (native GP with linear-scaling coefficient fitting), selects the
simplest candidate within 10% of the best validation NMSE, and computes evidence on
test. It writes:

| file | content |
|---|---|
| `selected_equation.json` | versioned AST, parameters with IDs, units, domain, LaTeX |
| `candidates.jsonl` | whole archive: raw/simplified forms, train and validation scores |
| `splits.parquet` | split membership by stable sample ID |
| `metrics.parquet` / `metrics.json` | evidence records (scope, split, reference source, ...) |
| `search_summary.json` | budget, usage, termination reason, per-generation trace |
| `fit_manifest.json` | settings, dataset fingerprint, environment, artifact hashes |
| `report/` | report regenerated from the files above |

Pass a known law with `--reference="-(k*x)"` to add structure metrics; it is used
only by the evaluator. `srdiscovery evaluate runs/hooke --data other.csv` scores the
saved equation on further held-out data, and `srdiscovery report runs/hooke`
rebuilds the report without running search.

![Hooke's law: data and the recovered line](../assets/fig-hooke.png)

*Illustration: the recovered equation and score are from the run above; the points are schematic.*
{ .caption }

### Why that equation

Every candidate has a complexity and a validation error. The selected equation is the
simplest one on the Pareto front whose error is within 10% of the best:

![Pareto front of complexity against validation error](../assets/fig-pareto.png)

*Illustration of the selection rule (the dashboard draws the real front for every trial).*
{ .caption }

## 2. Simple harmonic oscillator (dynamical SR)

`examples/data/sho.csv` holds 20 trajectories (`group_id`) of `x'' = -4x` from
independent initial conditions.

```bash
uv run srdiscovery fit-dynamics examples/data/sho.csv --states x,v --time t --group-column group_id \
    --operators add,sub,mul --max-depth 3 --seed 11 --output runs/sho --reference '{"x": "v", "v": "-4*x"}'
```

![Oscillator: held-out trajectories and the discovered equations' rollouts](../assets/fig-oscillator.png)

*Illustration: the equations are those recovered by the core smoke study; the trajectories are schematic.*
{ .caption }

Whole trajectories are assigned to train/validation/test. Derivatives are estimated
per trajectory (second-order central differences), each RHS is searched on training
trajectories and selected on validation trajectories, and the exported
`EquationSystem` is integrated from each held-out trajectory's first state.
`derivative_label` metrics (error against finite-difference estimates) are reported
separately from `rollout` metrics (simulated vs observed states, one replication
unit per trajectory). Add `--calibration rollout` to refit coefficients by rollout
on the training trajectories.

## 3. Studies

`examples/studies/core_smoke.yaml` crosses both problems with two noise levels and
two seeds. `study validate` checks the spec and plans trials; `study run` stores the
resolved study, plan, shared data fingerprints and split membership before executing;
`study resume` skips trials whose completion marker and artifact hashes verify;
`report` rebuilds tables and figures from stored metrics only.
