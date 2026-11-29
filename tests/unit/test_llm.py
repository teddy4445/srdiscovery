"""LLM scorer: reply validation, cache keys, disclosure, replay and in-search effect."""

import numpy as np
import pytest

from srdiscovery.expressions import Grammar, parse
from srdiscovery.knowledge.llm import (
    CallableProvider,
    HeuristicProvider,
    LLMCandidatePenalty,
    LLMConfig,
    PromptTemplate,
    ReplayMissError,
    ReplayProvider,
    ScoreCache,
    cache_key,
    parse_reply,
)
from srdiscovery.search import ScoringContext, SearchBudget, SearchProblem
from srdiscovery.search.native import GeneticProgramSearch
from srdiscovery.systems import load_problem

UNITS = {"k": "N/m", "x": "m", "mass": "kg", "force": "N"}
BUDGET = SearchBudget(max_generations=8, population_size=60)


@pytest.fixture(scope="module")
def hooke():
    o = load_problem("algebraic/hooke").generate(seed=3, noise=0.05).observations
    X = {v: o.columns[v] for v in ("k", "x", "mass")}
    return SearchProblem(train=X, y_train=o.columns["force"], variables=("k", "x", "mass"),
                         target="force", grammar=Grammar(max_depth=4, max_size=15))


def heuristic():
    return HeuristicProvider(units=UNITS, target="force", implausible=("mass",))


@pytest.mark.parametrize("text,status", [
    ("### [1, 0.5, 0.25]", "ok"), ("blah ### [0.2,0.2,0.2] tail", "ok"),
    ("[1, 1, 1]", "malformed_reply"), ("### [1, 1]", "malformed_reply"),
    ("### [1.5, 0, 0]", "malformed_reply"), ("### [a, b, c]", "malformed_reply"),
    ("### [nan, 0, 0]", "malformed_reply")])
def test_reply_validation(text, status):
    assert parse_reply(text).status == status


def test_penalty_definition():
    r = parse_reply("### [1, 0.5, 0.0]")
    assert r.penalty == pytest.approx(1 - 1.5 / 3)
    assert parse_reply("### [0, 5, 10]", (0, 10)).penalty == pytest.approx(0.5)


def test_cache_key_separates_semantics_and_conditions():
    base = dict(target="y", prompt_id="p", model_id="m", model_revision="r",
                decoding={"temperature": 0}, answer_disclosed=False)
    a = cache_key(expression_key=parse("pdiv(x, k)").key(), **base)
    b = cache_key(expression_key=parse("x / k").key(), **base)
    c = cache_key(expression_key=parse("x / k").key(), **{**base, "answer_disclosed": True})
    d = cache_key(expression_key=parse("x / k").key(), **{**base, "model_revision": "r2"})
    assert len({a, b, c, d}) == 4


def test_answer_disclosure_requires_opt_in_and_never_leaks():
    assert PromptTemplate("D").answer_disclosed and not PromptTemplate("E").answer_disclosed
    with pytest.raises(ValueError, match="discloses"):
        LLMCandidatePenalty(heuristic(), ScoreCache(), target="force",
                            config=LLMConfig(prompt_variant="F"))
    ev = LLMCandidatePenalty(heuristic(), ScoreCache(), target="force",
                             config=LLMConfig(prompt_variant="C"), experiment="springs",
                             ground_truth="-(k*x)")
    assert ev.ground_truth is None  # not rendered into a non-disclosed prompt
    prompt = ev.template.render("k*x", target="force", experiment="springs")
    assert "Known correct" not in prompt
    ev2 = LLMCandidatePenalty(heuristic(), ScoreCache(), target="force",
                              config=LLMConfig(prompt_variant="D", allow_answer_disclosure=True),
                              ground_truth="-(k*x)")
    assert ev2.answer_disclosed and "-(k*x)" in ev2.template.render(
        "k*x", target="force", ground_truth="-(k*x)")


def test_record_then_offline_replay(hooke, tmp_path):
    path = tmp_path / "replay.jsonl"
    ev = LLMCandidatePenalty(heuristic(), ScoreCache(path), target="force",
                             config=LLMConfig(weight=0.5))
    rec = GeneticProgramSearch().search(hooke, BUDGET, seed=1, evaluator=ev)
    assert rec.coupling_mode == "in_search" and ev.stats.model_calls > 0
    rp = LLMCandidatePenalty(ReplayProvider("heuristic-standin", "v1"),
                             ScoreCache(path, read_only=True), target="force",
                             config=LLMConfig(weight=0.5))
    rep = GeneticProgramSearch().search(hooke, BUDGET, seed=1, evaluator=rp)
    assert rp.stats.model_calls == 0 and rp.stats.cache_hits > 0
    assert [c.key for c in rep.candidates] == [c.key for c in rec.candidates]
    with pytest.raises(ReplayMissError, match="offline"):
        GeneticProgramSearch().search(hooke, BUDGET, seed=2, evaluator=rp)
    neutral = LLMCandidatePenalty(ReplayProvider("heuristic-standin", "v1"),
                                  ScoreCache(path, read_only=True), target="force",
                                  config=LLMConfig(weight=0.5, on_replay_miss="neutral"))
    GeneticProgramSearch().search(hooke, BUDGET, seed=2, evaluator=neutral)
    assert neutral.stats.replay_misses > 0 and neutral.stats.model_calls == 0


def test_llm_scores_change_the_search(hooke):
    plain = GeneticProgramSearch().search(hooke, BUDGET, seed=1)
    ev = LLMCandidatePenalty(heuristic(), ScoreCache(), target="force",
                             config=LLMConfig(weight=0.5))
    guided = GeneticProgramSearch().search(hooke, BUDGET, seed=1, evaluator=ev)
    assert [c.key for c in plain.candidates] != [c.key for c in guided.candidates]
    judge = heuristic()

    def mean_penalty(cs):
        return np.mean([1 - np.mean(judge.score_expression(c.expression))
                        for c in cs.candidates[:5]])

    assert mean_penalty(guided) < mean_penalty(plain)


def test_malformed_replies_and_call_budget(hooke):
    bad = CallableProvider(lambda p: "I think it is fine", model_id="bad")
    ev = LLMCandidatePenalty(bad, ScoreCache(), target="force", config=LLMConfig())
    ctx = ScoringContext(hooke.train, hooke.y_train, "train", hooke.grammar)
    s = ev.score(parse("k * x"), ctx)
    assert s.valid and "malformed_reply" in s.flags and s.terms["llm_penalty"] == 1.0
    ev_inv = LLMCandidatePenalty(bad, ScoreCache(), target="force",
                                 config=LLMConfig(on_malformed="invalid"))
    assert ev_inv.score(parse("k * x"), ctx).status == "malformed_reply"
    capped = LLMCandidatePenalty(heuristic(), ScoreCache(), target="force",
                                 config=LLMConfig(max_model_calls=2))
    for e in ("k*x", "k*mass", "x*mass", "k+x"):
        capped.score(parse(e), ctx)
    assert capped.stats.model_calls == 2 and capped.stats.budget_exhausted == 2
