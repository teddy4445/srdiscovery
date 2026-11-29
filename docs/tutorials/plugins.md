# Writing a plugin

srdiscovery discovers components through Python entry points. Two groups exist:

![Where plugins attach: the library, srbench and the entry points](../assets/architecture.png)

| Group | Component | Protocol | Contract check |
|---|---|---|---|
| `srdiscovery.engines` | search engine | `srdiscovery.search.SearchEngine` (`engine_id`, `capabilities()`, `search(problem, budget, *, seed, evaluator=None)`) | `srdiscovery.testing.check_engine_contract(engine)` |
| `srdiscovery.reconstructors` | latent-variable reconstructor | `srdiscovery.reconstruction.protocol.Reconstructor` (`reconstructor_id`, `requires`, `fit`, `latent_columns`, `to_dict`) | `srdiscovery.testing.check_reconstructor_contract(cls, obs, train_mask, **options)` |

A complete example lives in `examples/plugins/srdiscovery-example-plugin/`: a
random-sampling search engine and a PCA reconstructor.

## 1. Declare entry points

```toml
[project.entry-points."srdiscovery.engines"]
random_sampling = "srd_example_plugin:RandomSamplingSearch"

[project.entry-points."srdiscovery.reconstructors"]
pca_latent = "srd_example_plugin:PCAReconstructor"
```

After `pip install -e .` the components appear in `srdiscovery engines` and can be named
in studies (`matrix: {engine: [native_gp, random_sampling]}`, or
`reconstruction: [none, pca_latent]` in a `partial_observability` study). For notebooks and tests without
installing, register at runtime:

```python
from srdiscovery.plugins import registry
registry.register("random_sampling", "srd_example_plugin:RandomSamplingSearch")
registry.register("pca_latent", "srd_example_plugin:PCAReconstructor",
                  group="srdiscovery.reconstructors")
```

## 2. Engine rules

- Search sees only `SearchProblem` (training rows, inner validation, grammar). Never read
  outer-test data or reference laws; there is no way to reach them through the problem.
- Return a `CandidateSet` of `Candidate`s built from the library's AST (`Var`, `Const`,
  `Call` with registry operator IDs), so export parity holds by construction. If your
  backend has its own operator semantics (e.g. gplearn's 0.001 protection threshold),
  register distinct operator IDs rather than reusing ours.
- Report the coupling mode honestly: `in_search` only if the `evaluator` you were given
  scored candidates during search; `rerank` if it only re-scored a finished archive;
  `native_fit` otherwise. Refuse an evaluator you cannot honour.
- Same seed, same candidates (`seed_control=True`), or declare `seed_control=False`.
- Declare the equation forms you serve. Explicit-map engines can declare
  `srdiscovery.search.protocol.REDUCIBLE_FORMS`: the workflows reduce ODE, delay,
  discrete-map and PDE problems to explicit targets.

## 3. Reconstructor rules

- `fit(obs, train_mask)` uses training rows only and returns `self`.
- `latent_columns(obs)` returns finite arrays for every row, named so they cannot clash
  with observed variables.
- `to_dict()` carries everything needed to re-apply the fitted transform (it is stored
  with the equation); provide `from_dict` if `reconstructor_from_dict` does not know your
  `kind`.
- `requires` is `ordered_trajectories`, `independent_events` or `any`.

## 4. Test with the shared contracts

```python
from srdiscovery.testing import check_engine_contract, check_reconstructor_contract

def test_engine_contract():
    check_engine_contract(RandomSamplingSearch())
```

The repository runs the example plugin through the same checks and through a study and a
`partial_observability` workflow (`tests/contracts/test_example_plugin.py`).

## 5. Extension packages (data, problems, physics, prompts)

A package that adds *content* rather than one component registers a module under the
`srdiscovery.extensions` entry point. The library imports it the first time a registry
lookup misses (a generator, problem, physics system, prompt version or reply format it
does not know), so studies can name the extension's content directly.

```toml
[project.entry-points."srdiscovery.extensions"]
mylab = "mylab_sr.extension"
```

```python
# mylab_sr/extension.py
from pathlib import Path
from srdiscovery.systems.catalog import register_problem_path
from srdiscovery.systems.generators import register_generator
from srdiscovery.reconstruction.physics_models import SystemSpec, register_system
from srdiscovery.knowledge.llm.prompts import register_template
from srdiscovery.knowledge.llm.scorer import register_reply_parser

register_problem_path(Path(__file__).parent / "problems")   # <family>/<name>.yaml files

@register_generator("my_rig")
def my_rig(*, seed, noise=0.0, **params): ...                 # returns GeneratedData

register_system(SystemSpec(name="my_pendulum", ...))          # for UKF / PINN arms
register_template("lab-v1", render_fn)                         # prompt_version: lab-v1
register_reply_parser("lab", parse_fn)                         # reply_format: lab
```

Set `SRDISCOVERY_NO_EXTENSIONS=1` to run with the library alone;
`srdiscovery.plugins.load_extensions()` returns the import errors of extensions that
failed to load. The repository's `srbench` package (`benchmarks/`) is a complete example.
