"""Adapter-specific semantics: gplearn protected operators, DEAP in-search
coupling, PySR export and availability, early stopping."""

import numpy as np
import pytest

from srdiscovery.expressions import Grammar, evaluate, parse
from srdiscovery.expressions.export import from_sympy
from srdiscovery.search import ErrorComplexityObjective, ScoreBreakdown, SearchBudget, SearchProblem
from srdiscovery.search.native import GeneticProgramSearch


def problem(n=150, seed=0, ops=None):
    rng = np.random.default_rng(seed)
    x, v = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    return SearchProblem(train={"x": x, "v": v}, y_train=-4.0 * x + 0.5 * v, variables=("x", "v"),
                         target="y", grammar=Grammar(operators=ops or {"add": 1, "sub": 1,
                                                                       "mul": 1}, max_depth=3))


class Reversed:
    def score(self, eq, ctx):
        b = ErrorComplexityObjective().score(eq, ctx)
        return b if not b.valid else ScoreBreakdown(-b.terms["nmse"], terms={
            "reversed": -b.terms["nmse"], "complexity": b.terms["complexity"]})


def test_gplearn_operator_semantics_are_exact():
    pytest.importorskip("gplearn")
    from gplearn._program import _Program
    from gplearn.functions import _function_map as F

    from srdiscovery.search.adapters.gplearn import program_to_expr

    prog = [F["add"], F["div"], 0, 1, F["add"], F["log"], 1, F["inv"], 1]
    p = _Program(function_set=[F["add"], F["div"], F["log"], F["inv"]],
                 arities={1: [F["log"], F["inv"]], 2: [F["add"], F["div"]]}, init_depth=(2, 3),
                 init_method="full", n_features=2, const_range=(-1, 1), metric=None,
                 p_point_replace=0.05, parsimony_coefficient=0.0,
                 random_state=np.random.RandomState(0), program=prog)
    # denominators inside (1e-10, 1e-3): gplearn protection fires, ours (pdiv) would not
    x0 = np.array([1.0, 2.0, 3.0, 4.0])
    x1 = np.array([5e-4, 2e-4, 1e-5, 0.5])
    expr = program_to_expr(prog, ["a", "b"])
    assert set(expr.operators()) == {"add", "gp_div", "gp_log", "gp_inv"}
    native = p.execute(np.column_stack([x0, x1]))
    np.testing.assert_allclose(evaluate(expr, {"a": x0, "b": x1}), native, rtol=0, atol=0)
    wrong = parse("pdiv(a, b) + (plog(b) + pinv(b))")
    assert not np.allclose(evaluate(wrong, {"a": x0, "b": x1}), native)


def test_gplearn_rejects_in_search_objective_and_reranks_on_request():
    pytest.importorskip("gplearn")
    from srdiscovery.search.adapters.gplearn import GplearnAdapter

    budget = SearchBudget(max_generations=3, population_size=60)
    with pytest.raises(ValueError, match="rerank"):
        GplearnAdapter().search(problem(), budget, seed=0, evaluator=Reversed())
    cs = GplearnAdapter(rerank=True).search(problem(), budget, seed=0, evaluator=Reversed())
    assert cs.coupling_mode == "rerank"
    native = GplearnAdapter().search(problem(), budget, seed=0)
    assert native.coupling_mode == "native_fit"
    assert max(native.trace[0]["export_parity_max_abs"]) < 1e-12
    with pytest.raises(ValueError, match="cannot represent"):
        GplearnAdapter().search(problem(ops={"add": 1, "exp": 1}), budget, seed=0)


def test_deap_is_deterministic_and_couples_in_search():
    pytest.importorskip("deap")
    from srdiscovery.search.adapters.deap import DEAPAdapter

    budget = SearchBudget(max_generations=6, population_size=60)
    a = DEAPAdapter().search(problem(), budget, seed=4)
    b = DEAPAdapter().search(problem(), budget, seed=4)
    assert [c.key for c in a.candidates] == [c.key for c in b.candidates]
    rev = DEAPAdapter().search(problem(), budget, seed=4, evaluator=Reversed())
    assert a.coupling_mode == "native_fit" and rev.coupling_mode == "in_search"
    best_a = min(c.train.terms.get("nmse", np.inf) for c in a.candidates)
    obj = ErrorComplexityObjective()
    from srdiscovery.search import ScoringContext

    p = problem()
    ctx = ScoringContext(p.train, p.y_train, "train", p.grammar)
    best_rev = min(obj.score(c.expression, ctx).terms["nmse"] for c in rev.candidates)
    assert best_rev > best_a + 0.1
    assert max(a.trace[0]["export_parity_max_abs"]) < 1e-12


def test_from_sympy_conversion():
    sp = pytest.importorskip("sympy")
    x, k = sp.symbols("x k")
    X = {"x": np.linspace(0.5, 2, 9), "k": np.linspace(1, 3, 9)}
    for s in (-k * x, k / x ** 2, sp.sqrt(x) + sp.sin(k), sp.exp(x) * x ** 3 - 2 * k, x ** -1):
        e = from_sympy(s)
        ref = sp.lambdify((x, k), s, "numpy")(X["x"], X["k"])
        np.testing.assert_allclose(evaluate(e, X), np.broadcast_to(ref, (9,)), rtol=1e-12)


def test_pysr_adapter_with_fake_backend():
    sp = pytest.importorskip("sympy")
    from srdiscovery.search.adapters.pysr import PySRAdapter

    x, v = sp.symbols("x v")
    eqs = [{"sympy_format": -4.0 * x + 0.5 * v, "equation": "-4x + 0.5v"},
           {"sympy_format": -4.0 * x, "equation": "-4x"}]

    class FakePySR:
        def __init__(self, **kw):
            self.kw = kw

        def fit(self, X, y, variable_names):
            self.names = variable_names

        @property
        def equations_(self):
            return eqs

        def predict(self, X, index):
            f = sp.lambdify((x, v), eqs[index]["sympy_format"], "numpy")
            return np.broadcast_to(f(X[:, 0], X[:, 1]), (len(X),))

    ad = PySRAdapter(regressor_factory=FakePySR)
    cs = ad.search(problem(ops={"add": 1, "sub": 1, "mul": 1, "pdiv": 1}),
                   SearchBudget(max_generations=5, population_size=30), seed=0)
    assert cs.candidates[0].train.terms["nmse"] < 1e-20
    assert max(cs.trace[0]["export_parity_max_abs"]) < 1e-12
    assert cs.trace[0]["operators"]["binary"] == ["+", "-", "*", "/"]
    with pytest.raises(ValueError, match="rerank"):
        ad.search(problem(), seed=0, evaluator=Reversed())


def test_pysr_unavailable_without_julia(monkeypatch):
    from srdiscovery.plugins import registry

    monkeypatch.delenv("PYTHON_JULIAPKG_EXE", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    info = registry.info("pysr")
    assert not info.available


def test_plateau_early_stop():
    p = problem()
    cs = GeneticProgramSearch(stop_nmse=None).search(
        p, SearchBudget(max_generations=200, population_size=40, early_stop_rel_improvement=1e-3,
                        early_stop_patience=3), seed=0)
    assert cs.termination_reason == "early_stop_plateau"
    assert cs.budget_used["generations"] < 200


def test_gpgomea_and_aifeynman_adapters_with_fake_backends():
    pytest.importorskip("sympy")
    from srdiscovery.search.adapters.external import AIFeynmanAdapter, GPGOMEAAdapter

    p = problem(ops={"add": 1, "sub": 1, "mul": 1, "pdiv": 1})
    X = np.column_stack([p.train[v] for v in p.variables])
    truth = -4.0 * X[:, 0] + 0.5 * X[:, 1]

    def gomea(X, y, names, budget, seed, **kw):
        return [("-4.0*x0 + 0.5*x1", truth), ("x0*x1 +", None)]  # second one fails to parse

    cs = GPGOMEAAdapter(runner=gomea).search(p, SearchBudget(max_generations=2), seed=0)
    assert cs.candidates[0].train.terms["nmse"] < 1e-20
    assert cs.trace[0]["export_parity_max_abs"] == [0.0] and cs.trace[0]["parse_failures"]
    ai = AIFeynmanAdapter(runner=lambda X, y, names, budget, seed, **kw:
                          [f"-4*{names[0]} + {names[1]}/2", f"{names[0]}"])
    cs = ai.search(p, seed=0)
    assert len(cs) == 2 and cs.coupling_mode == "native_fit"

    class Custom:
        def score(self, e, ctx):
            return None

    with pytest.raises(ValueError, match="native_fit"):
        GPGOMEAAdapter(runner=gomea).search(p, seed=0, evaluator=Custom())


def test_comparison_engines_report_exact_unavailability():
    from srdiscovery.plugins import registry

    for name, needle in (("gpgomea", "C++ extension"), ("aifeynman", "PyTorch")):
        info = registry.info(name)
        if not info.available:
            assert needle in info.reason
