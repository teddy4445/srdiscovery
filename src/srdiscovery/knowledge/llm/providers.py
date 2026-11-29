"""LLM providers.

* ``ReplayProvider`` - answers only from a recorded cache; a miss raises
  ``ReplayMiss`` (an offline run never goes online).
* ``HeuristicProvider`` - a deterministic **stand-in, not a language
  model**: it scores dimensional consistency with the units module,
  simplicity from complexity, and realism from declared implausible
  variables. Used to record CI replay fixtures and smoke runs; results from
  it say nothing about any real LLM.
* ``CallableProvider`` - wraps a user function ``prompt -> reply``.
* ``TransformersProvider`` - optional local Hugging Face model
  (temperature 0 / greedy); requires ``transformers`` + weights.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from ...expressions.ast import Expr


class ReplayMiss(LookupError):
    pass


@dataclass
class ProviderReply:
    text: str
    model_id: str
    model_revision: str
    latency_s: float = 0.0


class ReplayProvider:
    """Never generates; the scorer serves hits from its cache and calls this on a miss."""

    model_id = "replay"
    model_revision = "n/a"
    live = False

    def __init__(self, model_id: str, model_revision: str, *,
                 fixture_header: dict | None = None) -> None:
        self.model_id, self.model_revision = model_id, model_revision
        self.fixture_header = fixture_header or {}

    def generate(self, prompt: str, **_) -> ProviderReply:
        from .cache import stack_mismatch

        msg = "no recorded reply for this key (offline replay)"
        diff = stack_mismatch(self.fixture_header)
        if diff:
            msg += ("; the fixture was recorded on a different numeric stack ("
                    + ", ".join(f"{k}: recorded {a}, running {b}" for k, (a, b) in diff.items())
                    + "). Re-record it with tools/record_llm_fixture.py or install the pinned "
                    "versions (uv sync --locked)")
        elif not self.fixture_header:
            msg += "; the fixture has no stack header (recorded before header support)"
        raise ReplayMiss(msg)


@dataclass
class HeuristicProvider:
    units: Mapping[str, str]
    target: str
    implausible: tuple[str, ...] = ()
    model_id: str = "heuristic-standin"
    model_revision: str = "v1"
    complexity_scale: float = 15.0
    live: bool = True
    calls: int = field(default=0, init=False)

    def score_expression(self, expr: Expr) -> tuple[float, float, float]:
        from ..units import infer_units

        chk = infer_units(expr, self.units, target=self.target)
        dim = 1.0 if chk.consistent else 0.0
        simp = max(0.0, 1.0 - expr.complexity() / self.complexity_scale)
        used = set(expr.variables())
        real = 0.0 if used & set(self.implausible) else 1.0
        return round(dim, 3), round(simp, 3), round(real, 3)

    def generate(self, prompt: str, *, expression: Expr | None = None, **_) -> ProviderReply:
        if expression is None:
            raise ValueError("HeuristicProvider needs the structured expression")
        self.calls += 1
        c = self.score_expression(expression)
        return ProviderReply(f"### [{c[0]}, {c[1]}, {c[2]}]", self.model_id, self.model_revision)


@dataclass
class CallableProvider:
    fn: Callable[[str], str]
    model_id: str
    model_revision: str = "unspecified"
    live: bool = True

    def generate(self, prompt: str, **_) -> ProviderReply:
        import time

        t0 = time.perf_counter()
        text = self.fn(prompt)
        return ProviderReply(text, self.model_id, self.model_revision, time.perf_counter() - t0)


#: Short names for common open instruction-tuned models.
MODEL_PRESETS = {"mistral": "mistralai/Mistral-7B-Instruct-v0.3",
                 "llama": "meta-llama/Llama-2-7b-chat-hf",
                 "falcon": "tiiuae/falcon-7b-instruct"}


class TransformersProvider:  # pragma: no cover - needs model weights
    """Greedy decoding with Hugging Face ``transformers``. ``load_in_4bit=True``
    uses bitsandbytes NF4 with double quantisation and fp16 compute (128 new tokens)."""

    live = True

    def __init__(self, model_id: str, revision: str, max_new_tokens: int = 128,
                 load_in_4bit: bool = False) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = MODEL_PRESETS.get(model_id, model_id)
        self.model_id, self.model_revision = model_id, revision
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        kw = {}
        if load_in_4bit:
            import torch
            from transformers import BitsAndBytesConfig

            kw = {"quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16), "device_map": "auto"}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **kw)
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str, **_) -> ProviderReply:
        import time

        t0 = time.perf_counter()
        ids = self.tok(prompt, return_tensors="pt")
        out = self.model.generate(**ids, do_sample=False, max_new_tokens=self.max_new_tokens)
        text = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return ProviderReply(text, self.model_id, self.model_revision, time.perf_counter() - t0)
