"""Simple harmonic oscillator through the public Python API.

Run:  uv run python examples/harmonic_oscillator.py [output_dir]

Trajectories with independent initial conditions are split by trajectory
(grouped split). Each state's right-hand side is searched on training
trajectories, selected on validation trajectories, and evaluated on held-out
trajectories. Derivative fit and rollout accuracy are reported separately.
"""

import sys
from pathlib import Path

import srdiscovery
from srdiscovery.data import ObservationSet

DATA = Path(__file__).resolve().parent / "data"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/sho_api")
obs = ObservationSet.from_csv(str(DATA / "sho.csv"), inputs=[], states=["x", "v"],
                              group="group_id", time="t")
result = srdiscovery.fit_dynamics(
    obs, seed=11, grammar={"operators": {"add": 1, "sub": 1, "mul": 1}, "max_depth": 3},
    budget={"max_generations": 20, "population_size": 150},
    solver={"method": "RK45", "rtol": 1e-8, "atol": 1e-10},
    calibration="rollout",  # refit coefficients by rollout on training trajectories
    reference={"x": "v", "v": "-4*x"},  # evaluation only
)
print("selected system:", result.best_equation)
for m in result.metrics:
    if m["split"] == "test" and m["scope"] in ("derivative_label", "rollout", "structure"):
        print(f"  test {m['scope']:<16} {m['target']:<6} {m['metric']:<20} {m['value']}")
result.save(out)
print("report:", srdiscovery.generate_report(out))
