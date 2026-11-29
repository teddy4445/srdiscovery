"""Graph-regularised SR on a table: compare tabular and dual (tabular + graph) scoring.

The dual objective adds a kNN-graph embedding error and an MMD term computed with a
frozen graph autoencoder, which helps under heavy-tailed noise.
"""

import numpy as np

import srdiscovery

rng = np.random.default_rng(2)
n = 160
x, k = rng.uniform(0.1, 1.0, n), rng.uniform(1.0, 5.0, n)
data = {"x": x, "k": k, "eta": rng.normal(size=n),
        "F": -k * x + 0.05 * rng.standard_t(2, n)}
kw = dict(target="F", mode="tabular", seed=0,
          budget={"max_generations": 8, "population_size": 60},
          encoder_options={"hidden": 8, "embedding": 4, "steps": 60})

for rep in ("tabular", "dual"):
    res = srdiscovery.fit_graph(data, representation=rep, **kw)
    print(f"{rep:8s}", res.summary())
