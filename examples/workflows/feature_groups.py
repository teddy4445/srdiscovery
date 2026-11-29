"""Feature-group search: pick one of several equivalent measurements per group.

Synthetic Stokes settling: v = (rho_p - rho_f) g d^2 / (18 mu). Diameter is measured
twice (d, r = d/2) and viscosity as dynamic (mu) or kinematic (nu); two distractors.
"""

import numpy as np

import srdiscovery

rng = np.random.default_rng(0)
n = 200
d = rng.uniform(3e-4, 1e-3, n)
rho_p, rho_f = rng.uniform(2000, 8000, n), rng.uniform(900, 1300, n)
mu = rng.uniform(0.05, 0.2, n)
data = {"d": d, "r": d / 2, "rho_p": rho_p, "rho_f": rho_f, "mu": mu, "nu": mu / rho_f,
        "temperature": rng.uniform(280, 320, n), "width": rng.uniform(0.05, 0.5, n),
        "v": (rho_p - rho_f) * 9.81 * d**2 / (18 * mu)}

res = srdiscovery.fit_feature_groups(
    data, target="v",
    feature_groups=[["d", "r"], ["rho_p"], ["rho_f"], ["mu", "nu"]],
    ga_runs=2, feature_selection={"population": 8, "generations": 3},
    budget={"max_generations": 10, "population_size": 80},
    grammar={"operators": {"add": 1, "sub": 1, "mul": 1, "pdiv": 1, "square": 1},
             "max_depth": 5, "max_size": 15},
    seed=0)
print("equation:", res.summary())
print("gates:", res.details.get("gates"))
