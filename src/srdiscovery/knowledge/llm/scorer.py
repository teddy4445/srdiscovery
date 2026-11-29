"""LLM plausibility penalty as an in-search candidate objective.

``total = NMSE + parsimony * complexity + weight * c`` with
``c = 1 - (c1 + c2 + c3) / 3`` from the model's dimensional-consistency,
simplicity and realism scores (after Taheri et al., LLM-guided SR, Sci. Rep. 2026).
Replies must match ``### [c1, c2, c3]`` with every value in ``score_range``;
anything else is ``malformed_reply`` and handled by ``on_malformed``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from ...expressions.ast import Expr
from ...search.objectives import ErrorComplexityObjective
from ...search.protocol import ScoreBreakdown, ScoringContext
from .cache import ScoreCache, cache_key, semantic_key
from .prompts import PromptTemplate
from .providers import ReplayMiss

_REPLY = re.compile(r"###\s*\[\s*([^\]]*)\]")


class ReplayMissError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMScore:
    status: str  # "ok" | "malformed_reply" | "replay_miss" | "budget_exhausted"
    scores: tuple[float, float, float] | None
    penalty: float | None
    raw: str | None
    reason: str | None = None


_LIST = re.compile(r"\[.*?\]", re.DOTALL)


#: Reply parsers by name (``LLMConfig.reply_format``); extensions add more with
#: ``register_reply_parser``.
REPLY_PARSERS: dict = {}


def register_reply_parser(name: str, parse) -> None:
    """``parse(text: str, score_range) -> LLMScore``."""
    REPLY_PARSERS[name] = parse


def parse_reply(text: str, score_range: tuple[float, float] = (0.0, 1.0)) -> LLMScore:
    m = _REPLY.search(text or "")
    if not m:
        return LLMScore("malformed_reply", None, None, text, "reply lacks '### [c1, c2, c3]'")
    try:
        vals = [float(x) for x in m.group(1).split(",")]
    except ValueError:
        return LLMScore("malformed_reply", None, None, text, "non-numeric score")
    lo, hi = score_range
    if len(vals) != 3:
        return LLMScore("malformed_reply", None, None, text, f"expected 3 scores, got {len(vals)}")
    if not all(np.isfinite(v) and lo <= v <= hi for v in vals):
        return LLMScore("malformed_reply", None, None, text, f"score outside [{lo}, {hi}]")
    norm = [(v - lo) / (hi - lo) for v in vals]
    return LLMScore("ok", tuple(vals), 1.0 - sum(norm) / 3.0, text)


@dataclass
class LLMConfig:
    weight: float = 0.1
    prompt_variant: str = "A"
    decoding: dict = field(default_factory=lambda: {"temperature": 0.0, "do_sample": False})
    on_malformed: str = "penalize"  # "penalize" (c = 1) | "invalid"
    on_replay_miss: str = "error"  # "error" | "neutral" (c = 0.5, flagged)
    max_model_calls: int | None = None
    score_range: tuple[float, float] = (0.0, 1.0)
    allow_answer_disclosure: bool = False
    prompt_version: str = "default-v1"
    #: "strict" (``### [c1, c2, c3]``) or a parser registered with register_reply_parser
    reply_format: str = "strict"

    @classmethod
    def from_dict(cls, d: dict | None) -> LLMConfig:
        d = dict(d or {})
        if "score_range" in d:
            d["score_range"] = tuple(d["score_range"])
        if "prompt_version" in d:
            from ..._deprecations import resolve

            d["prompt_version"] = resolve("prompt_version", d["prompt_version"])
        return cls(**d)

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


@dataclass
class LLMStats:
    model_calls: int = 0
    cache_hits: int = 0
    replay_misses: int = 0
    malformed: int = 0
    budget_exhausted: int = 0
    fallback_neutral: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class LLMCandidatePenalty:
    objective_id = "nmse_parsimony_llm/v1"

    def __init__(self, provider, cache: ScoreCache, *, target: str, config: LLMConfig | None = None,
                 columns: dict | None = None, experiment: str | None = None,
                 ground_truth: str | None = None, parsimony: float = 1e-3) -> None:
        self.provider = provider
        self.cache = cache
        self.target = target
        self.config = config or LLMConfig()
        self.template = PromptTemplate(self.config.prompt_variant, self.config.prompt_version)
        if self.config.reply_format != "strict" and self.config.reply_format not in REPLY_PARSERS:
            from ...plugins import load_extensions

            load_extensions()
        if self.config.reply_format != "strict" and self.config.reply_format not in REPLY_PARSERS:
            raise ValueError(f"unknown reply_format {self.config.reply_format!r}; registered: "
                             f"{['strict', *sorted(REPLY_PARSERS)]}")
        if self.template.answer_disclosed and not self.config.allow_answer_disclosure:
            raise ValueError(f"prompt variant {self.config.prompt_variant} discloses the answer; "
                             "set allow_answer_disclosure: true to run it as a labelled arm")
        if ground_truth is not None and not self.template.answer_disclosed:
            ground_truth = None  # never leak the reference into non-disclosed prompts
        self.columns, self.experiment, self.ground_truth = columns, experiment, ground_truth
        self.base = ErrorComplexityObjective(parsimony=parsimony)
        self.stats = LLMStats()

    @property
    def answer_disclosed(self) -> bool:
        return self.template.answer_disclosed

    def key(self, expr: Expr) -> str:
        return cache_key(expression_key=semantic_key(expr), target=self.target,
                         prompt_id=self.template.prompt_id,
                         model_id=self.provider.model_id,
                         model_revision=self.provider.model_revision,
                         decoding=self.config.decoding, answer_disclosed=self.answer_disclosed)

    def llm_score(self, expr: Expr) -> LLMScore:
        k = self.key(expr)
        rec = self.cache.get(k)
        if rec is not None:
            self.stats.cache_hits += 1
            return self._parse(rec["raw_reply"])
        if not getattr(self.provider, "live", False):
            self.stats.replay_misses += 1
            if self.config.on_replay_miss == "error":
                raise ReplayMissError(f"replay miss for {expr} (key {k}); offline run stays offline")
            return LLMScore("replay_miss", None, 0.5, None, "no recorded reply")
        if self.config.max_model_calls is not None and \
                self.stats.model_calls >= self.config.max_model_calls:
            self.stats.budget_exhausted += 1
            return LLMScore("budget_exhausted", None, 0.5, None, "max_model_calls reached")
        prompt = self.template.render(str(expr), target=self.target, columns=self.columns,
                                      experiment=self.experiment, ground_truth=self.ground_truth)
        t0 = time.perf_counter()
        try:
            reply = self.provider.generate(prompt, expression=expr, **self.config.decoding)
        except ReplayMiss as exc:
            self.stats.replay_misses += 1
            if self.config.on_replay_miss == "error":
                raise ReplayMissError(str(exc)) from exc
            return LLMScore("replay_miss", None, 0.5, None, str(exc))
        self.stats.model_calls += 1
        self.stats.latency_s += time.perf_counter() - t0
        parsed = self._parse(reply.text)
        if not self.cache.read_only:
            self.cache.put({"key": k, "expression": str(expr), "expression_key": semantic_key(expr),
                            "target": self.target, "prompt_id": self.template.prompt_id,
                            "model_id": reply.model_id, "model_revision": reply.model_revision,
                            "decoding": self.config.decoding,
                            "answer_disclosed": self.answer_disclosed, "raw_reply": reply.text,
                            "parsed": list(parsed.scores) if parsed.scores else None,
                            "status": parsed.status})
        return parsed

    def _parse(self, text: str) -> LLMScore:
        if self.config.reply_format != "strict":
            return REPLY_PARSERS[self.config.reply_format](text, self.config.score_range)
        return parse_reply(text, self.config.score_range)

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown:
        base = self.base.score(equation, context)
        if not base.valid:
            return base
        s = self.llm_score(equation)
        flags = list(base.flags)
        penalty = s.penalty
        if s.status == "malformed_reply":
            self.stats.malformed += 1
            flags.append("malformed_reply")
            if self.config.on_malformed == "invalid":
                return ScoreBreakdown(float("inf"), "malformed_reply", dict(base.terms), flags,
                                      dict(base.resources), s.reason)
            penalty = 1.0
        elif s.status != "ok":
            flags.append(s.status)
            if s.status == "fallback_neutral":
                self.stats.fallback_neutral += 1
        terms = dict(base.terms)
        if s.scores:
            terms.update({"llm_dimensional": s.scores[0], "llm_simplicity": s.scores[1],
                          "llm_realism": s.scores[2]})
        terms["llm_penalty"] = float(penalty)
        terms["llm_weighted"] = self.config.weight * float(penalty)
        return ScoreBreakdown(base.total + self.config.weight * float(penalty), "valid", terms, flags,
                              {**base.resources, "model_calls": self.stats.model_calls},
                              s.reason)
