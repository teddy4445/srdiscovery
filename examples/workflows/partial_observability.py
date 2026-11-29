"""Partial observability: SR when both masses of a collision are unobserved.

Search may use only the pre-collision velocities u1, u2. The post-collision velocity of
the partner (v2) is side information: the reconstructor may use it to infer a latent
substitute z for the hidden masses, but search never sees v2 itself.
"""

import srdiscovery
from srdiscovery.systems import load_problem

events = load_problem("events/two_body_collision").generate(seed=0, n_events=300).observations
common = dict(target="v1", hidden=["m1", "m2"], side_information=["v2"], seed=0,
              budget={"max_generations": 15, "population_size": 150},
              reference="((m1 - m2) * u1 + 2 * m2 * u2) / (m1 + m2)")   # evaluation only


def test_r2(res):
    return next(m["value"] for m in res.metrics if m["split"] == "test" and m["metric"] == "r2")


for arm in ("none", "gaussian_mixture"):
    res = srdiscovery.fit_partial_observability(events, reconstruction=arm, **common)
    print(f"{arm:17s}", res.summary(), "| test R2", round(test_r2(res), 3))
