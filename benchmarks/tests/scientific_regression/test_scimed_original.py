"""SciMED features ported from the original repository."""

import numpy as np
import pytest
import yaml

from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar, evaluate, parse
from srdiscovery.search import SearchBudget, SearchProblem
from srdiscovery.search.native.las_vegas import LasVegasTreeSearch, iter_trees, tree_space_size
from srdiscovery.systems import load_problem
from srdiscovery.systems.generators import generate
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.feature_groups import (
    FeatureGroupSearchConfig,
    run_feature_group_search,
    structure_key,
)


@pytest.mark.parametrize("case", ["B", "C", "C_guess"])
def test_settling_cases_satisfy_reference_exactly(case):
    g = generate("scimed_settling", seed=0, case=case, noise=0.0, n_samples=500)
    o = g.observations
    pred = evaluate(g.reference["Cd"], dict(o.columns))
    np.testing.assert_allclose(pred, o.columns["Cd"], rtol=1e-12)


def test_case_b_has_33_features_in_9_groups_with_paper_indices():
    g = generate("scimed_settling", seed=0, case="B", n_samples=50)
    groups = g.metadata["feature_groups"]
    assert len(groups) == 9 and sum(map(len, groups)) == 33
    assert [len(x) for x in groups[:4]] == [7, 7, 7, 7]
    names = g.metadata["paper_names"]
    assert names["y30"] == "drho_rhoa" and names["y31"] == "gd_V2"   # f2 = 1.33 y30 y31


def test_case_d_drops_velocity_and_case_c_noise_is_one_dataset_factor():
    d = generate("scimed_settling", seed=0, case="D", n_samples=50).observations
    assert "V" not in d.columns and "nu" not in d.columns and not d.ids_with_role("target") == []
    g = generate("scimed_settling", seed=0, case="C", noise=0.02, n_samples=200)
    o = g.observations
    ratio = o.columns["Cd"] / evaluate(parse("13.08 * (rhop - rhoa) * d / (rhoa * V * V)"),
                                       dict(o.columns))
    np.testing.assert_allclose(ratio, g.metadata["noise_factor"], rtol=1e-12)
    assert 0.98 <= g.metadata["noise_factor"] <= 1.02


def test_exp_a_matches_original_generator_contract():
    g = generate("scimed_constant_acceleration", seed=1, noise=0.02)
    o = g.observations
    assert len(o) == 400
    for c in ("v0", "a", "t", "v"):
        np.testing.assert_allclose(o.columns[c], np.round(o.columns[c], 2))
    assert o.columns["a"].min() >= 5 and o.columns["a"].max() <= 9
    rel = o.columns["v"] / (o.columns["v0"] + o.columns["a"] * o.columns["t"]) - 1
    assert np.nanmax(np.abs(rel[o.columns["v"] > 5])) < 0.025


def test_input_noise_types():
    p = load_problem("scimed/exp_c")
    clean = p.generate(seed=0, noise=0.0, n_samples=100).observations
    inp = p.generate(seed=0, noise=0.05, noise_type="inputs", n_samples=100)
    both = p.generate(seed=0, noise=0.05, noise_type="both", n_samples=100).observations
    np.testing.assert_array_equal(inp.observations.columns["Cd"], clean.columns["Cd"])
    assert not np.array_equal(inp.observations.columns["d"], clean.columns["d"])
    assert np.max(np.abs(inp.observations.columns["d"] / clean.columns["d"] - 1)) <= 0.05
    assert not np.array_equal(both.columns["Cd"], clean.columns["Cd"])
    assert inp.metadata["input_noise"]["columns"] == ["rhoa", "V", "d", "rhop"]


def test_noise_type_axis_keeps_target_ids_and_separates_conditions():
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    base = {"schema_version": 1, "study_id": "n", "seeds": 2,
            "matrix": {"problem": ["scimed/exp_a"], "noise": [0.02]}}
    a = plan_study(load_study(base))
    b = plan_study(load_study({**base, "matrix": {**base["matrix"],
                                                  "noise_type": ["target", "inputs"]}}))
    assert len(a.trials) == 2 and len(b.data_conditions) == 4
    assert set(a.data_conditions) <= set(b.data_conditions)  # target IDs unchanged


def test_exhaustive_las_vegas_enumerates_and_recovers():
    assert tree_space_size(5, 2, 2) == 64 == sum(1 for _ in iter_trees(5, ["add", "mul"],
                                                                        ["a", "b"]))
    rng = np.random.default_rng(0)
    a, b, c = (rng.uniform(1, 2, 300) for _ in range(3))
    y = 3.0 * (a * b + c) - 1.0
    p = SearchProblem(train={"a": a, "b": b, "c": c}, y_train=y, variables=("a", "b", "c"),
                      target="y", grammar=Grammar(operators={"add": 1, "sub": 1, "mul": 1,
                                                             "pdiv": 1}))
    cs = LasVegasTreeSearch(enumeration="exhaustive", size_range=(5,)).search(p, seed=0)
    assert cs.termination_reason == "space_exhausted"
    assert cs.candidates[0].train.terms["nmse"] < 1e-20
    capped = LasVegasTreeSearch(enumeration="exhaustive", size_range=(7,), n_samples=500)
    assert capped.search(p, seed=0).termination_reason == "space_capped"


def test_structure_key_is_commutative():
    assert structure_key(parse("2*k*x")) == structure_key(parse("x*(k*3)")) or \
        structure_key(parse("k*x")) == structure_key(parse("x*k"))


def test_reference_loss_matches_original_formula():
    from srdiscovery.search.objectives import LossObjective
    from srdiscovery.search.protocol import ScoringContext

    x = np.array([1.0, 2.0, 3.0])
    y = np.array([1.5, 2.0, 2.0])
    sb = LossObjective("mse_mae_max", 0.0).score(
        parse("x"), ScoringContext({"x": x}, y, "train", Grammar()))
    e = x - y
    assert sb.terms["loss_mse_mae_max"] == pytest.approx(
        np.mean(e ** 2) + np.mean(np.abs(e)) + np.max(y - x))


def test_reference_code_gate_and_parsimony_grid():
    p = load_problem("scimed/exp_a")
    g = p.generate(seed=0, noise=0.02)
    sp = make_split(g.observations, policy="random_rows", fractions=p.split["fractions"], seed=1)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=4, population_size=40), seed=3)
    cfg = FeatureGroupSearchConfig(ga_runs=2, gate_rule="t_test_or_consensus", p_value_threshold=1.01,
                       ga_parsimony=[0.01, 0.025],
                       lv={"mode": "fallback", "enumeration": "exhaustive", "size_range": [5]})
    r = run_feature_group_search(g.observations, sp, target="v", config=cfg, settings=st,
                   reference=g.reference["v"], reference_source="original")
    q = r.details["gates"]["quality"]
    assert q["rule"] == "t_test_or_consensus" and not q["passed"] and 0 <= q["mean_t_test_p_value"] <= 1
    assert r.details["las_vegas"]["ran"] and r.details["las_vegas"]["reason"] == "gate_failed"
    assert {run["parsimony"] for run in r.details["ga_runs"]} <= {0.01, 0.025}
    targets = {m.target for m in r.metrics if m.metric == "structure_recovered"}
    assert {"v", "v:ga", "v:las_vegas"} <= targets


@pytest.mark.parametrize("profile", ["reference", "paper"])
def test_paper_recipe_plans(profile):
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    recipe = yaml.safe_load(open("benchmarks/papers/scimed/study.yaml"))
    counts = {n: plan_study(load_study(s, profile=profile)).counts()
              for n, s in recipe["studies"].items()}
    assert counts["exp_f"]["planned"] == 32 * (5 if profile == "reference" else 20)
    assert counts["table3"].get("unavailable", 0) > 0     # comparison engines recorded


def test_modal_outcomes_rule():
    from srdiscovery.experiments.report import modal_outcomes

    trials = [{"trial_id": str(i), "cond_problem": "p", "status": "completed", "equation": e}
              for i, e in enumerate(["y = (2 * (k * x))", "y = (3 * (x * k))", "y = (k + x)"])]
    rows = modal_outcomes(trials, ["cond_problem"])
    assert rows[0][-2] == "2/3"


@pytest.mark.integration
def test_scimed_with_tpot_automl():
    pytest.importorskip("tpot")
    p = load_problem("scimed/exp_a")
    g = p.generate(seed=0, noise=0.02)
    sp = make_split(g.observations, policy="random_rows", fractions=p.split["fractions"], seed=1)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=3, population_size=30), seed=3)
    cfg = FeatureGroupSearchConfig(ga_runs=1, automl={"model": "tpot", "options": {"max_time_mins": 0.2}},
                       lv={"mode": "fallback", "enumeration": "exhaustive", "size_range": [5]})
    r = run_feature_group_search(g.observations, sp, target="v", config=cfg, settings=st)
    assert r.details["automl"]["validation_r2"] > 0.5
