"""Contract tests every search engine must pass (native engine always,
optional adapters when their extra is installed)."""

import numpy as np
import pytest

from srdiscovery.expressions import Grammar, evaluate
from srdiscovery.expressions.export import (
    compile_python_source,
    sympy_callable,
    to_python_source,
    to_sympy,
)
from srdiscovery.plugins import registry
from srdiscovery.search import COUPLING_MODES, SearchBudget, SearchEngine, SearchProblem


def problem():
    rng = np.random.default_rng(2)
    x, v = rng.uniform(-1, 1, 150), rng.uniform(-1, 1, 150)
    return SearchProblem(train={"x": x, "v": v}, y_train=-4.0 * x + 0.5 * v, variables=("x", "v"),
                         target="d_v", grammar=Grammar(operators={"add": 1, "sub": 1, "mul": 1},
                                                       max_depth=3))


ENGINES = [n for n in registry.names() if registry.info(n).available]


def test_registry_lists_builtin_engines():
    assert "native_gp" in registry.names() and "sindy" in registry.names()
    assert registry.info("native_gp").available


@pytest.mark.parametrize("name", ENGINES)
def test_engine_contract(name):
    eng = registry.create_engine(name)
    assert isinstance(eng, SearchEngine)
    caps = eng.capabilities()
    if "explicit_map" not in caps.equation_forms:  # field-coordinate engines (pinn_sr)
        with pytest.raises(ValueError):
            eng.search(problem(), SearchBudget(max_generations=2))
        return
    assert caps.engine_id == name
    assert set(caps.coupling_modes) <= set(COUPLING_MODES)
    p = problem()
    cs = eng.search(p, SearchBudget(max_generations=8, population_size=60), seed=0)
    assert cs.engine == name and cs.termination_reason
    assert cs.coupling_mode in caps.coupling_modes
    assert len(cs) > 0
    for c in cs.candidates[:10]:
        assert c.train.valid and np.isfinite(c.complexity)
        native = evaluate(c.expression, p.train)
        # export parity on the same valid inputs: Python source and SymPy
        np.testing.assert_allclose(compile_python_source(to_python_source(c.expression))(p.train),
                                   native, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sympy_callable(to_sympy(c.expression), ["x", "v"])(p.train),
                                   native, rtol=1e-9, atol=1e-9)


def test_unavailable_engine_reports_reason():
    info = registry.info("does_not_exist")
    assert not info.available and "no component" in info.reason


@pytest.mark.integration
def test_sindy_export_parity_and_coupling():
    pytest.importorskip("pysindy")
    eng = registry.create_engine("sindy")
    p = problem()
    cs = eng.search(p, seed=0)
    assert max(cs.trace[0]["export_parity_max_abs"]) < 1e-9  # backend vs exported AST
    from srdiscovery.search import ErrorComplexityObjective, ScoreBreakdown

    class Custom:
        def score(self, e, ctx):
            return ScoreBreakdown(0.0)

    with pytest.raises(ValueError, match="native_fit"):
        eng.search(p, seed=0, evaluator=Custom())
    assert isinstance(ErrorComplexityObjective(), object)
