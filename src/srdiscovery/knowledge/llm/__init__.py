"""LLM-guided candidate scoring with recorded replay."""

from .cache import ScoreCache, cache_key
from .prompts import PROMPT_VERSION, VARIANT_PARTS, PromptTemplate
from .providers import CallableProvider, HeuristicProvider, ReplayMiss, ReplayProvider
from .scorer import LLMCandidatePenalty, LLMConfig, LLMScore, ReplayMissError, parse_reply

__all__ = [
    "PROMPT_VERSION", "VARIANT_PARTS", "CallableProvider", "HeuristicProvider",
    "LLMCandidatePenalty", "LLMConfig", "LLMScore", "PromptTemplate", "ReplayMiss",
    "ReplayMissError", "ReplayProvider", "ScoreCache", "cache_key", "parse_reply",
]
