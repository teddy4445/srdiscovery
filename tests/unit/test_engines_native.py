"""Session 8: EQL and Symbolic PINN engines, logistic-map support/query protocol,
Navier-Stokes cylinder wake on a MAC grid."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar, evaluate, parse
from srdiscovery.plugins import registry
from srdiscovery.search import SearchBudget
from srdiscovery.search.native.eql import simplify_affine
from srdiscovery.search.protocol import SearchProblem
from srdiscovery.workflows.direct import SearchSettings


def _problem(f, ops):
    rng = np.random.default_rng(0)
    x, y, z = (rng.uniform(-1, 1, 300) for _ in range(3))
    return SearchProblem(train={"x": x, "y": y, "z": z}, y_train=f(x, y, z),
                         variables=("x", "y", "z"), target="t",
                         grammar=Grammar(operators={o: 1.0 for o in ops}))


def test_eql_recovers_and_simplifies_product_plus_sine():
    p = _problem(lambda x, y, z: x * y + np.sin(z), ("add", "mul", "sin", "cos"))
    eng = registry.create_engine("eql", {"steps": 1500})
    cs = eng.search(p, seed=0)
    best = cs.candidates[0]
    assert best.train.terms["nmse"] < 1e-8 and best.complexity <= 15
    assert max(t["export_parity"] for t in cs.trace) < 1e-8
    assert "sin" in best.key and "mul(x,y)" in best.key.replace("mul(y,x)", "mul(x,y)")
    with pytest.raises(ValueError):
        eng.search(p, evaluator=object())


def test_eql_respects_grammar_units():
    eng = registry.create_engine("eql", {"steps": 300, "l1": [1e-3]})
    p = _problem(lambda x, y, z: 2 * x - z, ("add", "mul"))
    u = eng._units(p.grammar)
    assert u["sin"] == 0 and u["cos"] == 0 and u["mul"] > 0
    best = eng.search(p, seed=1).candidates[0]
    assert "sin" not in best.key and best.train.terms["nmse"] < 1e-6


def test_simplify_affine_flattens_nested_maps():
    e = parse("2 * (0.5 * (x + 1) * (y - 1)) + sin(0 * z + 3 * (x - x))")
    s = simplify_affine(e)
    b = {"x": np.array([0.3, -1.2]), "y": np.array([2.0, 0.5]), "z": np.array([1.0, 2.0])}
    assert np.allclose(evaluate(s, b), evaluate(e, b))
    assert "sin" not in s.key()  # sin(0) folded


def test_symbolic_pinn_guards():
    from srdiscovery.search.native.pinn_sr import _stlsq, library

    assert library(["u", "v"], 2) == [(), ("u",), ("v",), ("u", "u"), ("u", "v"), ("v", "v")]
    rng = np.random.default_rng(0)
    A = np.column_stack([np.ones(200), rng.normal(size=200), rng.normal(size=200)])
    y = 3 * A[:, 1] + 0.01 * rng.normal(size=200)
    xi = _stlsq(A, y, 0.1)
    assert xi[0] == 0 and xi[2] == 0 and abs(xi[1] - 3) < 0.01
    eng = registry.create_engine("pinn_sr")
    with pytest.raises(ValueError):
        eng.search(_problem(lambda x, y, z: x, ("add",)))
    assert set(eng.capabilities().equation_forms) == {"pde_rhs", "ode_rhs"}




def test_pinn_sr_recovers_oscillator_from_noisy_trajectories():
    from srdiscovery.systems.generators import generate
    from srdiscovery.workflows.graph import run_graph

    g = generate("simple_harmonic_oscillator", seed=0, noise=0.02, n_trajectories=6,
                 n_points=51)
    sp = make_split(g.observations, policy="grouped",
                    fractions={"train": 0.5, "validation": 0.25, "test": 0.25}, seed=1)
    st = SearchSettings(engine="pinn_sr",
                        engine_options={"steps_data": 600, "steps_joint": 600,
                                        "parsimony": 0.01},
                        grammar=Grammar.from_dict({"operators": {"add": 1, "mul": 1}}),
                        budget=SearchBudget(), seed=0)
    r = run_graph(g.observations, sp, dx=0.0, bc="periodic", representation="tabular",
                  mode="trajectory", target="v", features=["x"], settings=st,
                  reference=g.reference["v"], reference_source="analytic", geometry=False)
    eq = r.model.equations["v"].expression
    assert abs(float(evaluate(eq, {"x": np.array([1.0]), "v": np.array([0.0])})[0]) + 4.0) < 0.3
    assert r.details["pinn_sr"]["library_size"] == 6


def test_planner_skips_engine_problem_pairs_excluded_by_study():
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    spec = load_study({"schema_version": 1, "study_id": "x", "seeds": [1],
                       "matrix": {"problem": ["algebraic/hooke", "ode/simple_harmonic_oscillator"],
                                  "engine": ["native_gp", "pinn_sr"]},
                       "exclude": [{"engine": "pinn_sr", "problem": "algebraic/hooke"}]})
    assert len(plan_study(spec).trials) == 3
