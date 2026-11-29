![srdiscovery: find the equation behind your data](assets/srdiscovery-banner.png)

# srdiscovery

A Python library for scientific symbolic regression: fit equations from data, discover
dynamical laws, and run equation-discovery studies with explicit splits, provenance,
resume and report regeneration. Everything runs on a CPU-only install. Developed by the
[Applied Computational Mathematics Lab (ACML)](https://acml.teddylazebnik.com/).

<div class="site-only">
<video controls preload="none" poster="assets/srdiscovery-intro-poster.png" src="assets/srdiscovery-intro.mp4"></video>
<p class="caption">A 90-second introduction: fit, studies, the dashboard and these docs.</p>
</div>

![How srdiscovery finds an equation](assets/how-it-works.png)

```bash
pip install -e ".[board]"           # from a clone; `pip install sr-ecosystem` once released
```

```python
import srdiscovery

res = srdiscovery.fit(X, y, engine="native_gp", seed=0)
print(res.best_equation, res.to_latex())

# one entry point per capability, all returning the same FitResult
srdiscovery.fit_feature_groups(data, target="v", feature_groups=[["d", "r"], ["mu", "nu"]])
srdiscovery.fit_partial_observability(obs, target="v1", hidden=["m1", "m2"],
                                      reconstruction="gaussian_mixture")
srdiscovery.distill(data, target="y", teacher="random_forest", target_mode="cross_fit")
srdiscovery.fit_graph(data, target="F", representation="dual")
```

```python
from srdiscovery.sklearn import SymbolicRegressor   # works in Pipeline / GridSearchCV
SymbolicRegressor(budget={"max_generations": 20}).fit(X, y).predict(X_new)
```

```bash
srdiscovery board --logdir runs     # live web dashboard (pip install "sr-ecosystem[board]")
```

![The six capabilities and the search engines](assets/capabilities.png)

| Capability | Function | Study `workflow:` |
|---|---|---|
| Direct SR on tables | `fit`, `fit_observations` | `direct` |
| ODE / delay / map / PDE right-hand sides | `fit_dynamics` | `dynamics` |
| Grouped feature selection + AutoML + consensus SR | `fit_feature_groups` | `feature_group_search` |
| Hidden variables + latent reconstruction | `fit_partial_observability` | `partial_observability` |
| Teacher distillation (outputs / activations) | `distill` | `output_distillation`, `activation_distillation` |
| Dual tabular–graph scoring | `fit_graph` | `graph` |
| Generative enrichment of sparse fields | `fit_enriched` | `generative_enrichment` |
| Closure inside a known motion equation | `fit_closure` | `closure` |

Engines: native GP, Las Vegas tree search, EQL, PINN-SR, and adapters for SINDy,
gplearn, DEAP, PySR, Feyn, GP-GOMEA and AI Feynman (`srdiscovery engines`).

## Results

Equations recovered on the bundled examples and smoke studies (reproduce them with
`examples/demo_runs.py` and `srbench verify-smoke`):

![Laws recovered from data](assets/fig-gallery.png)

## Principles

- Search sees only training data and the inner validation partition; outer-test labels
  and reference laws reach evaluation only.
- Trajectories and events default to grouped splits; paired arms reuse the same split.
- Every evidence record states its scope, split and reference source.
- Study trials write atomically, resume verifies hashes, reports regenerate from disk.

Features were learned from a set of published SR methods; which paper motivated which
feature is tracked in the repository's `benchmarks/` package (`srbench`), which is not
part of this library.

---

[![Applied Computational Mathematics Lab](assets/acml-logo.svg){ .ink-logo width="220" }](https://acml.teddylazebnik.com/)

srdiscovery is developed by the [Applied Computational Mathematics Lab (ACML)](https://acml.teddylazebnik.com/).
See [Credits](credits.md).
