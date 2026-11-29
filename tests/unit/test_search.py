import numpy as np
import pytest

from srdiscovery.expressions import Grammar, parse
from srdiscovery.search import (
    Candidate,
    ErrorComplexityObjective,
    ParetoArchive,
    ScoreBreakdown,
    ScoringContext,
    SearchBudget,
    SearchProblem,
    SelectionPolicy,
    fit_affine,
)
from srdiscovery.search.native import GeneticProgramSearch


def hooke_problem(n=120, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    k, x, m = rng.uniform(10, 100, n), rng.uniform(-0.2, 0.2, n), rng.uniform(0.1, 2, n)
    y = -k * x + (rng.normal(0, noise * np.std(k * x), n) if noise else 0)
    return SearchProblem(train={"k": k, "x": x, "mass": m}, y_train=y,
                         variables=("k", "x", "mass"), target="force",
                         grammar=Grammar(max_depth=4, max_size=15))


BUDGET = SearchBudget(max_generations=10, population_size=80)


def test_native_search_is_deterministic():
    p = hooke_problem(noise=0.02)
    a = GeneticProgramSearch().search(p, BUDGET, seed=7)
    b = GeneticProgramSearch().search(p, BUDGET, seed=7)
    assert [c.key for c in a.candidates] == [c.key for c in b.candidates]
    assert [c.train.total for c in a.candidates] == [c.train.total for c in b.candidates]
    assert a.trace == b.trace


def test_search_recovers_hooke_structure():
    p = hooke_problem(noise=0.02)
    cs = GeneticProgramSearch().search(p, BUDGET, seed=3)
    best = min(cs.candidates, key=lambda c: c.train.total)
    from srdiscovery.expressions import numeric_equivalence

    assert numeric_equivalence(best.expression, parse("-(k*x)"), p.train, rtol=0.02).equivalent


class ReversedObjective:
    """Reverses candidate ordering: higher error scores better."""

    def score(self, equation, context):
        base = ErrorComplexityObjective().score(equation, context)
        if not base.valid:
            return base
        nm = base.terms["nmse"]
        return ScoreBreakdown(-nm, terms={"reversed": -nm, "complexity": base.terms["complexity"]})


def test_in_search_callback_changes_outcome():
    p = hooke_problem()
    engine = GeneticProgramSearch(linear_scaling=False, refine_constants=False)
    normal = engine.search(p, BUDGET, seed=5)
    rev = engine.search(p, BUDGET, seed=5, evaluator=ReversedObjective())
    assert rev.coupling_mode == "in_search" and normal.coupling_mode == "native_fit"
    ctx = ScoringContext(p.train, p.y_train, "train", p.grammar)
    obj = ErrorComplexityObjective()
    best_normal = min(obj.score(c.expression, ctx).terms["nmse"] for c in normal.candidates)
    best_rev = min(obj.score(c.expression, ctx).terms["nmse"] for c in rev.candidates)
    assert best_normal < 1e-6
    assert best_rev > 0.5  # the reversed objective drove search toward bad fits


def test_invalid_candidates_are_counted():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 50)
    x[0] = 0.0
    p = SearchProblem(train={"x": x}, y_train=x * 2, variables=("x",), target="y",
                      grammar=Grammar(operators={"div": 1.0, "log": 1.0, "add": 1.0}, max_depth=3))
    cs = GeneticProgramSearch().search(p, SearchBudget(max_generations=5, population_size=60), seed=1)
    assert sum(cs.invalid_counts.values()) > 0
    assert all(c.train.valid for c in cs.candidates)


def test_evaluation_budget_terminates():
    cs = GeneticProgramSearch(stop_nmse=None).search(
        hooke_problem(noise=0.05), SearchBudget(max_generations=100, population_size=50,
                                                max_evaluations=120), seed=0)
    assert cs.termination_reason == "max_evaluations"
    assert cs.budget_used["evaluations"] >= 120


def test_fit_affine_bic_drops_spurious_intercept():
    rng = np.random.default_rng(0)
    f = rng.normal(size=200)
    y = 3.0 * f + rng.normal(0, 0.01, 200)
    expr, _ = fit_affine(parse("x"), f, y)
    assert expr.op == "mul"  # scale kept, intercept not added
    y2 = 3.0 * f + 5.0
    expr2, _ = fit_affine(parse("x"), f, y2)
    assert expr2.op == "add"


def _cand(expr, err, cx):
    return Candidate(parse(expr), ScoreBreakdown(err, terms={"nmse": err}), cx)


def test_pareto_archive_order_independent():
    cs = [_cand("x", 0.5, 1), _cand("k", 0.5, 1), _cand("x*k", 0.1, 3), _cand("x+k", 0.2, 3),
          _cand("x*k*x", 0.1, 5)]
    a, b = ParetoArchive(), ParetoArchive()
    a.update(cs)
    b.update(reversed(cs))
    assert [c.key for c in a.members()] == [c.key for c in b.members()] == ["k", "mul(x,k)"]


def test_selection_policies():
    cands = [_cand("x", 0.3, 1), _cand("x*k", 0.1, 3), _cand("x*k+x", 0.099, 5)]
    for c, v in zip(cands, (0.3, 0.1, 0.0995)):
        c.validation = ScoreBreakdown(v, terms={"nmse": v})
    assert SelectionPolicy().select(cands) == 1  # simplest within 10% of best
    assert SelectionPolicy("best_validation").select(cands) == 2
    with pytest.raises(ValueError):
        SelectionPolicy(partition="test")
