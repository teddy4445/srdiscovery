"""Fix RIED's representative masks on independent development data (paper appendix).

For each system, every single maskable feature is hidden in turn and direct SR is run
on development data (seed 907, separate from every study seed); validation MAE, 1 - R²
and literal tree edit distance are min-max normalised and averaged into a damage score,
and :func:`srdiscovery.workflows.partial_observability.representative_masks` picks the lowest, central and
highest pairs and the highest triple. Output: ``papers/ried/representative_masks.json``.

    uv run python tools/ried_representative_masks.py [--generations 20 --population 200]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = {"ried/ball_drop": {"n_trajectories": 80, "n_points": 64},
           "ried/damped_pendulum": {"n_trajectories": 80, "n_points": 64},
           "ried/collision": {"n_events": 1280}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--population", type=int, default=200)
    ap.add_argument("--seed", type=int, default=907)
    ap.add_argument("--out", default=str(ROOT / "benchmarks/papers/ried/representative_masks.json"))
    a = ap.parse_args()

    from srdiscovery.data import make_split
    from srdiscovery.data.masks import MaskSpec
    from srdiscovery.expressions import Grammar
    from srdiscovery.search import SearchBudget
    from srdiscovery.systems import load_problem
    from srdiscovery.workflows.direct import SearchSettings
    from srdiscovery.workflows.partial_observability import (
        representative_masks,
        run_partial_observability,
    )

    out = {"seed": a.seed, "budget": {"max_generations": a.generations,
                                      "population_size": a.population}, "systems": {}}
    for pid, over in SYSTEMS.items():
        p = load_problem(pid)
        g = p.generate(seed=a.seed, **over)
        sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"],
                        seed=a.seed)
        st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                            budget=SearchBudget(max_generations=a.generations,
                                                population_size=a.population), seed=a.seed)
        scores = {}
        for f in g.metadata["maskable"]:
            r = run_partial_observability(g.observations, sp, target=p.target, mask=MaskSpec(f, (f,)),
                         reconstruction="none", settings=st, reference=g.reference[p.target],
                         reference_source="analytic")
            val = {m.metric: m.value for m in r.metrics if m.split == "validation"}
            ted = [m.value for m in r.metrics if m.metric == "literal_ted"]
            scores[f] = {"mae": val["mae"], "r2": val["r2"], "ted": ted[0] if ted else 0.0}
        out["systems"][pid] = {"scores": scores, **representative_masks(scores)}
        print(pid, out["systems"][pid]["pairs"], out["systems"][pid]["triple"])
    Path(a.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
