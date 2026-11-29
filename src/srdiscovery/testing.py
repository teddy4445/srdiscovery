"""Reusable contract checks for third-party plugins.

Plugin packages call these from their own test suites::

    from srdiscovery.testing import check_engine_contract
    def test_contract():
        check_engine_contract(MyEngine())

The checks are the ones the built-in engines pass in ``tests/contracts``.
"""

from __future__ import annotations

import numpy as np

from .expressions import Grammar, evaluate
from .expressions.export import compile_python_source, sympy_callable, to_python_source, to_sympy
from .search import COUPLING_MODES, SearchBudget, SearchEngine, SearchProblem


def contract_problem() -> SearchProblem:
    rng = np.random.default_rng(2)
    x, v = rng.uniform(-1, 1, 150), rng.uniform(-1, 1, 150)
    return SearchProblem(train={"x": x, "v": v}, y_train=-4.0 * x + 0.5 * v, variables=("x", "v"),
                         target="d_v", grammar=Grammar(operators={"add": 1, "sub": 1, "mul": 1},
                                                       max_depth=3))


def check_engine_contract(engine, *, budget: SearchBudget | None = None) -> None:
    """Protocol, capabilities, seed determinism, valid candidates and export parity."""
    assert isinstance(engine, SearchEngine), "engine must implement the SearchEngine protocol"
    caps = engine.capabilities()
    assert caps.engine_id == engine.engine_id
    assert caps.coupling_modes and set(caps.coupling_modes) <= set(COUPLING_MODES)
    p = contract_problem()
    budget = budget or SearchBudget(max_generations=8, population_size=60)
    cs = engine.search(p, budget, seed=0)
    assert cs.engine == engine.engine_id and cs.termination_reason
    assert cs.coupling_mode in caps.coupling_modes and len(cs) > 0
    if caps.seed_control:
        again = engine.search(p, budget, seed=0)
        assert [c.key for c in again.candidates] == [c.key for c in cs.candidates], \
            "same seed must give the same candidates"
    for c in cs.candidates[:10]:
        assert c.train.valid and np.isfinite(c.complexity)
        native = evaluate(c.expression, p.train)
        np.testing.assert_allclose(compile_python_source(to_python_source(c.expression))(p.train),
                                   native, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sympy_callable(to_sympy(c.expression), ["x", "v"])(p.train),
                                   native, rtol=1e-9, atol=1e-9)


def check_reconstructor_contract(cls, obs, train_mask, **options) -> None:
    """fit on train rows -> finite latent columns for every row -> to_dict/from_dict reload."""
    from .reconstruction import reconstructor_from_dict
    from .reconstruction.protocol import Reconstructor

    rec = cls(**options).fit(obs, train_mask)
    assert isinstance(rec, Reconstructor), "needs reconstructor_id, requires, fit, " \
        "latent_columns and to_dict (fit must return self)"
    assert rec.requires in ("ordered_trajectories", "independent_events", "any")
    cols = rec.latent_columns(obs)
    assert cols and all(np.shape(v) == (len(obs),) and np.isfinite(v).all()
                        for v in cols.values())
    d = rec.to_dict()
    assert isinstance(d, dict) and "kind" in d
    try:
        again = reconstructor_from_dict(d)
    except (KeyError, ValueError):
        again = cls.from_dict(d)
    for k, v in again.latent_columns(obs).items():
        np.testing.assert_allclose(v, cols[k])
