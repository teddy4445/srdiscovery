"""SciMED: grouped feature selection, enrichment lineage, gates/fallback,
performance-gap diagnostic, Las Vegas insertion points, 32-combination plan."""

import numpy as np
import pytest

from srdiscovery.data import ObservationSet, VariableSpec, make_split
from srdiscovery.expressions import Grammar
from srdiscovery.search import SearchBudget, SearchProblem
from srdiscovery.search.native.feature_selection import GroupedGeneticFeatureSelector
from srdiscovery.search.native.las_vegas import LasVegasTreeSearch
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.feature_groups import (
    FeatureGroupSearchConfig,
    knowledge_combinations,
    run_feature_group_search,
)

SMALL = SearchBudget(max_generations=8, population_size=80)


def table(seed=0, n=240):
    rng = np.random.default_rng(seed)
    a, b, c = rng.uniform(1, 3, n), rng.uniform(1, 3, n), rng.uniform(1, 3, n)
    cols = {"a": a, "a_alt": rng.uniform(1, 3, n), "b": b, "noise1": rng.uniform(1, 3, n),
            "c": c, "y": 2.0 * a * b + 0.0 * c}
    return ObservationSet([VariableSpec(k, "target" if k == "y" else "input") for k in cols],
                          cols, np.array([f"s{i}" for i in range(n)]), dataset_id="fs")


def test_feature_selection_picks_one_informative_feature_per_group():
    obs = table()
    sp = make_split(obs, seed=0)
    m = sp.mask(obs, "train")
    res = GroupedGeneticFeatureSelector(groups=[["a", "a_alt"], ["b", "noise1"]], seed=1,
                                        population=6, generations=4, folds=3).select(
        obs.bindings(None, m), obs.columns["y"][m])
    assert res.selected == ["a", "b"]
    assert len(res.selected) == 2 and res.cv_r2 > 0.8


def test_scimed_gates_fallback_and_enrichment_lineage():
    obs = table()
    sp = make_split(obs, seed=0)
    cfg = FeatureGroupSearchConfig(feature_groups=[["a", "a_alt"], ["b", "noise1"]], ga_runs=2,
                       consensus_fraction=1.01,  # unattainable -> deterministic fallback
                       enrichment={"n_samples": 60, "stability_max_rel_std": 0.5},
                       lv={"mode": "fallback", "max_leaves": 3, "n_samples": 300},
                       feature_selection={"population": 6, "generations": 3, "folds": 3})
    st = SearchSettings(grammar=Grammar(operators={"add": 1, "sub": 1, "mul": 1}, max_depth=3),
                        budget=SMALL, seed=2)
    r = run_feature_group_search(obs, sp, target="y", config=cfg, settings=st)
    d = r.details
    assert d["gates"]["consensus"]["passed"] is False
    assert d["las_vegas"]["ran"] and d["las_vegas"]["reason"] == "gate_failed"
    assert len(d["ga_runs"]) == 2
    assert d["enrichment"]["added_to"] == "train" and d["enrichment"]["kept"] > 0
    assert d["enrichment"]["lineage"]["origin"] == "synthetic"
    # validation/test rows are untouched by enrichment
    n_test = sum(1 for m in r.metrics if m.split == "test" and m.metric == "rmse" and m.n == 48)
    assert n_test == 1
    assert r.model.complexity() <= 9


def test_performance_gap_diagnostic_flags_search_limitation():
    rng = np.random.default_rng(0)
    n = 800
    x1, x2 = rng.uniform(-3, 3, n), rng.uniform(0.5, 2, n)
    cols = {"x1": x1, "x2": x2, "y": np.sin(3 * x1) * x2}
    obs = ObservationSet([VariableSpec(k, "target" if k == "y" else "input") for k in cols], cols,
                         np.array([f"s{i}" for i in range(n)]))
    cfg = FeatureGroupSearchConfig(ga_runs=1, automl={"model": "knn", "options": {"k": 3}},
                       lv={"mode": "fallback", "max_leaves": 2, "n_samples": 100})
    st = SearchSettings(grammar=Grammar(operators={"add": 1, "mul": 1}, max_depth=2, max_size=5),
                        budget=SearchBudget(max_generations=4, population_size=40), seed=0)
    r = run_feature_group_search(obs, make_split(obs, seed=1), target="y", config=cfg, settings=st)
    gap = r.details["performance_gap"]
    assert gap["flagged"] and gap["automl_validation_r2"] > 0.8 and gap["gap"] > 0.3


def test_las_vegas_sampling_policy_and_constraints():
    obs = table()
    X = {k: obs.columns[k] for k in ("a", "b", "c")}
    p = SearchProblem(train=X, y_train=obs.columns["y"], variables=("a", "b", "c"), target="y",
                      grammar=Grammar(operators={"add": 1, "mul": 1, "sub": 1}))
    lv = LasVegasTreeSearch(max_leaves=3, n_samples=400, must_include=("c",),
                            sampling_policy={"feature": "a", "fraction": 0.8}, stop_nmse=None)
    cs = lv.search(p, seed=0)
    assert all("c" in c.expression.variables() for c in cs.candidates)
    frac = cs.budget_used["policy_samples"] / cs.budget_used["evaluations"]
    assert 0.7 < frac < 0.9
    lv2 = LasVegasTreeSearch(max_leaves=2, n_samples=300)
    best = lv2.search(p, seed=0).candidates[0]
    assert best.train.terms["nmse"] < 1e-12  # 2*a*b found by sampling + coefficient fit


def test_knowledge_combinations_and_with_knowledge():
    combos = knowledge_combinations()
    assert len(combos) == 32 and len(set(combos)) == 32
    base = FeatureGroupSearchConfig(feature_groups=[["a"]], loss="mae", feature_weights={"a": 2.0},
                        sampling_policy={"feature": "a", "fraction": 0.8},
                        structural_constraints={"must_include": ["a"]})
    off = base.with_knowledge("00000")
    assert off.feature_groups is None and off.loss == "nmse" and not off.feature_weights
    assert off.sampling_policy is None and off.structural_constraints == {}
    assert base.with_knowledge("10101").loss == "nmse"


def test_settling_sphere_generator_groups():
    g = load_problem("algebraic/settling_sphere_stokes").generate(seed=0, noise=0.0)
    o = g.observations
    from srdiscovery.expressions import evaluate

    np.testing.assert_allclose(evaluate(g.reference["v"], o.columns), o.columns["v"], rtol=1e-12)
    np.testing.assert_allclose(o.columns["r"], o.columns["d"] / 2)
    missing = load_problem("algebraic/settling_sphere_stokes").generate(seed=0, drop=("mu", "nu"))
    assert "mu" not in missing.observations.columns
    with pytest.raises(ValueError):
        load_problem("algebraic/settling_sphere_stokes").generate(seed=0, regime="bad")
