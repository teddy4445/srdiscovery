"""LLM-guided SR features ported from bilgesi/SR-LLM-Integration."""

import numpy as np
import pytest
import yaml
from srbench.compat.llm_sr import original_llm_sr_distance, parse_reply_original

from srdiscovery.evaluation.tree_distance import expression_tree_distance
from srdiscovery.expressions import evaluate, parse
from srdiscovery.knowledge.llm.prompts import PromptTemplate
from srdiscovery.systems import load_problem
from srdiscovery.systems.generators import generate


@pytest.mark.parametrize("system", ["ball_drop", "shm", "wave"])
def test_generators_match_original_formulas(system):
    g = generate("llm_sr_physics", seed=0, system=system, noise=0.0)
    o = g.observations
    tgt = next(iter(g.reference))
    np.testing.assert_allclose(evaluate(g.reference[tgt], dict(o.columns)), o.columns[tgt],
                               atol=1e-12)
    assert o.ids_with_role("input") == ["m", "r", "h", "air_res", "t"] and len(o) == 500
    assert np.all(o.columns["t"] <= np.sqrt(2 * o.columns["h"] / 9.81) + 1e-12)


def test_gaussian_and_biased_noise_types():
    p = load_problem("llm_sr/ball_drop")
    clean = p.generate(seed=0, noise=0.0, n_samples=20000).observations
    biased = p.generate(seed=0, noise=0.02, noise_type="inputs_biased", n_samples=20000)
    h0, h1 = clean.columns["h"], biased.observations.columns["h"]
    shift = np.mean(h1 - h0) / np.mean(h0)
    assert shift == pytest.approx(0.01, abs=0.002)                 # mean = 1% of column mean
    assert np.std(h1 - h0) == pytest.approx(0.02 * np.std(h0), rel=0.05)
    np.testing.assert_array_equal(biased.observations.columns["v"], clean.columns["v"])
    tb = p.generate(seed=0, noise=0.02, noise_type="target_biased", n_samples=20000)
    np.testing.assert_array_equal(tb.observations.columns["h"], h0)
    g = p.generate(seed=0, noise=0.03, noise_type="both_gaussian", n_samples=2000)
    assert set(g.metadata["added_noise"]["columns"]) == {"m", "r", "h", "air_res", "t", "v"}


def test_original_prompt_is_verbatim_and_contexts_compose():
    a = PromptTemplate("A", "original-v1").render("sqrt(19.62*h)", target="v")
    assert a.startswith("### ROLE\nYou are an expert scientific-reasoning assistant.")
    # the original f-string escapes the quotes (\"), so the rendered prompt has plain quotes
    assert '#2 Equation: E = m + c\n   Output:  [0.05, 0.70, 0.15, "Units mismatch"]' in a
    assert "sqrt(19.62*h)" in a and "Context:" not in a
    h = PromptTemplate("H", "original-v1").render(
        "x", target="v", columns={"h": "drop height (m)"}, experiment="Experiment description: x",
        ground_truth="v(t) = sqrt(2 * g * h)")
    ctx = h.split("Context:\n", 1)[1]
    assert ctx.startswith("Data columns: h = drop height (m)\nExperiment description: x\n"
                          "By the way, the right formula is v(t) = sqrt(2 * g * h)")
    assert PromptTemplate("D", "original-v1").answer_disclosed
    with pytest.raises(ValueError, match="answer-disclosed"):
        PromptTemplate("D", "original-v1").render("x", target="v")
    assert PromptTemplate("A", "original-v1").prompt_id == "plausibility/A/original-v1"


@pytest.mark.parametrize("reply,status,penalty", [
    ('Thinking... [0.9, 0.8, 0.7, "fine"]', "ok", 1 - 0.8),
    ('first [0, 0, 0] then [1.5, -1, 0.5, "x"]', "ok", 1 - 0.5),   # last list, clipped
    ("no list here", "fallback_neutral", 0.5),
    ("[0.4, 0.4]", "fallback_neutral", 0.5),
])
def test_original_reply_parser(reply, status, penalty):
    s = parse_reply_original(reply)
    assert s.status == status and s.penalty == pytest.approx(penalty)


def test_expression_tree_distance_properties():
    d = expression_tree_distance
    assert d(parse("k*x"), parse("x*k")) == 0.0
    assert d(parse("cos(sqrt(1/m)*t)"), parse("cos(t*sqrt(1/m))")) == 0.0
    assert d(parse("a+b"), parse("a-b")) == 1.0
    v = d(parse("sqrt(2*9.81*h)"), parse("sqrt(19.62*h)"))
    assert 0 < v < 1
    assert d(parse("h + 1.0"), parse("h + 1.5")) == pytest.approx(0.05 / 3)


def test_original_distance_truncates_function_calls():
    # documents finding 4 of papers/llm_guided_sr/original_code.md
    assert original_llm_sr_distance("v(t) = sqrt(2 * g * h)", "v") == 0.0
    assert original_llm_sr_distance("add(mul(X0, X1), 0.5)", "add") == 0.0


def test_structure_metrics_report_expression_tree_distance():
    from srdiscovery.evaluation.structure import structure_metrics

    recs, _ = structure_metrics(parse("4.43 * sqrt(h)"), parse("sqrt(2 * 9.81 * h)"),
                                {"h": np.linspace(1, 100, 50)}, target="v", split="test",
                                reference_source="analytic", rtol=0.01)
    names = {r.metric: r.value for r in recs}
    assert 0 <= names["expression_tree_distance"] <= 1


def test_scorer_original_format_counts_fallbacks():
    from srdiscovery.expressions import Grammar
    from srdiscovery.knowledge.llm import LLMCandidatePenalty, LLMConfig, ScoreCache
    from srdiscovery.knowledge.llm.providers import CallableProvider
    from srdiscovery.search.protocol import ScoringContext

    replies = iter(['[0.9, 0.9, 0.9, "ok"]', "garbled"])
    prov = CallableProvider(lambda prompt, **_: next(replies), "fake", "r1")
    ev = LLMCandidatePenalty(prov, ScoreCache(), target="v", config=LLMConfig(
        prompt_version="original-v1", reply_format="original", weight=1.0))
    ctx = ScoringContext({"h": np.linspace(1, 2, 10)}, np.linspace(1, 2, 10), "train", Grammar())
    a, b = ev.score(parse("h"), ctx), ev.score(parse("h + 1"), ctx)
    assert a.terms["llm_penalty"] == pytest.approx(0.1)
    assert b.terms["llm_penalty"] == 0.5 and "fallback_neutral" in b.flags
    assert ev.stats.fallback_neutral == 1


@pytest.mark.parametrize("profile", ["reference", "paper"])
def test_llm_paper_recipe_plans(profile):
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    r = yaml.safe_load(open("benchmarks/papers/llm_guided_sr/study.yaml"))
    seeds = 5 if profile == "reference" else 25
    sp = load_study(r["studies"]["prompts"], profile=profile)
    assert len({t.condition["objective"] for t in plan_study(sp).trials}) == 9
    bench = plan_study(load_study(r["studies"]["benchmark"], profile=profile))
    assert len(bench.trials) == 3 * 4 * 4 * seeds
    prov = sp.objectives["prompt_D"]["provider"]
    assert prov == ("heuristic" if profile == "reference" else "transformers")


@pytest.mark.integration
def test_gplearn_supports_pexp_exactly():
    pytest.importorskip("gplearn")
    from srdiscovery.expressions import Grammar
    from srdiscovery.search import SearchBudget, SearchProblem
    from srdiscovery.search.adapters.gplearn import GplearnAdapter

    x = np.random.default_rng(0).uniform(0, 2, 200)
    p = SearchProblem(train={"x": x}, y_train=np.exp(x) + 1, variables=("x",), target="y",
                      grammar=Grammar(operators={"add": 1, "mul": 1, "pexp": 1}))
    cs = GplearnAdapter().search(p, SearchBudget(max_generations=5, population_size=200), seed=0)
    assert max(cs.trace[0]["export_parity_max_abs"]) == 0.0
