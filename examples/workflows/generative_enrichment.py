"""Generative enrichment: SR from sparsely sampled 2-D heat fields.

Validation runs keep only 4 frames; the arms fill in the rest by interpolation or a
latent generator (with physics correction) before SR estimates u_t = kappa * lap(u).
"""

import srdiscovery
from srdiscovery.systems import load_problem

data = load_problem("pde/heat_2d").generate(seed=0, n_runs=12)
for arm in ("real_only", "interpolation", "generative_physics"):
    res = srdiscovery.fit_enriched(
        data.observations, dx=data.metadata["dx"], retained_frames=4, arm=arm, seed=0,
        fractions={"train": 0.5, "validation": 0.25, "test": 0.25},
        budget={"max_generations": 6, "population_size": 60},
        grammar={"operators": {"add": 1, "sub": 1, "mul": 1}, "max_depth": 3, "max_size": 7},
        pipeline_options={"steps": 40} if arm.startswith("generative") else None,
        reference="0.1 * lap_u")
    print(f"{arm:20s}", res.summary())
