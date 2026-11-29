"""Hooke's law end to end through the public Python API.

Run:  uv run python examples/hooke_law.py [output_dir]

1. load examples/data/hooke.csv (k, x, distractor mass -> force)
2. fit with native genetic search (train), select on validation, evidence on test
3. save the candidate archive and selected equation
4. evaluate on a separate held-out file (reference law used only here)
5. regenerate the report from the saved artifacts (no search)
"""

import sys
from pathlib import Path

import pyarrow.csv as pacsv

import srdiscovery
from srdiscovery.data import ObservationSet

DATA = Path(__file__).resolve().parent / "data"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/hooke_api")
obs = ObservationSet.from_csv(str(DATA / "hooke.csv"), target="force",
                              units={"k": "N/m", "x": "m", "mass": "kg", "force": "N"})
result = srdiscovery.fit_observations(
    obs, target="force", seed=11, split_policy="random_rows",
    grammar={"operators": {"add": 1, "sub": 1, "mul": 1, "pdiv": 0.5}, "max_depth": 4},
    budget={"max_generations": 30, "population_size": 200},
)
print("selected:", result.best_equation)
print("latex:   ", result.best_equation.to_latex())
result.save(out)

held = pacsv.read_csv(str(DATA / "hooke_heldout.csv"))
X = {v: held.column(v).to_numpy() for v in result.best_equation.variables}
for m in result.evaluate(X, held.column("force").to_numpy(), reference="-(k*x)"):
    print(f"  heldout {m['scope']:<15} {m['metric']:<20} {m['value']}")

reloaded = srdiscovery.load_fit(out)  # from disk, no search
assert (reloaded.predict(X) == result.predict(X)).all()
print("report:", srdiscovery.generate_report(out))
