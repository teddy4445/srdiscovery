"""Bug-compatible pieces of the LLM-guided SR authors' code (bilgesi/SR-LLM-Integration,
Apache-2.0), registered into the library's prompt-template and reply-parser registries.

* prompt version ``"original-v1"``: the verbatim ``### ROLE / ### METRICS / ### FEW-SHOT
  EXAMPLES / ### TASK`` prompt (``src/llm_models.py``) with the context strings A-H of
  ``src/run_prompt_sensitivity.py`` appended under ``Context:``;
* reply format ``"original"``: ``parse_llm_response`` (last list, clipped, 0.5 fallback);
* :func:`original_llm_sr_distance`: ``ExpressionTree.distance`` with its parser quirks.
"""

from __future__ import annotations

import re

from srdiscovery.knowledge.llm.prompts import register_template
from srdiscovery.knowledge.llm.scorer import LLMScore, register_reply_parser

ORIGINAL_VERSION = "original-v1"
_LIST = re.compile(r"\[.*?\]", re.DOTALL)

# Verbatim from src/llm_models.py (identical for Mistral, Llama, Falcon and HuggingFaceLLM).
_ORIGINAL = """### ROLE
You are an expert scientific-reasoning assistant.
Return ONLY a Python-style list: [dim_corr, simp, sim, \"feedback\"]

### METRICS
dim_corr . 0 (wrong) → 1 (perfect)
simp     . 0 (complex) → 1 (simple)
sim      . 0 (unrealistic) → 1 (realistic)

### FEW-SHOT EXAMPLES
#1 Equation: x = v0 * t + 0.5 * g * t^2
   Output:  [0.95, 0.80, 0.92, \"Classic kinematics\"]
#2 Equation: E = m + c
   Output:  [0.05, 0.70, 0.15, \"Units mismatch\"]
#3 Equation: y = sin(sin(x))
   Output:  [0.90, 0.10, 0.40, \"Needless nesting\"]

### TASK
Equation to evaluate:
{equation}

{context}

Think step-by-step silently, then output the list only."""


def render_original(equation, parts, *, target, columns, experiment, ground_truth, variant):
    # Context strings of src/run_prompt_sensitivity.py: B = column descriptions,
    # C = "Experiment description: ...", D = "By the way, the right formula is ...",
    # joined with newlines in the order B, C, D.
    ctx = []
    if "columns" in parts:
        if not columns:
            raise ValueError(f"variant {variant} needs column descriptions")
        ctx.append("Data columns: " + ", ".join(f"{k} = {v}" for k, v in columns.items()))
    if "experiment" in parts:
        if not experiment:
            raise ValueError(f"variant {variant} needs an experiment description")
        ctx.append(experiment)
    if "ground_truth" in parts:
        if not ground_truth:
            raise ValueError(f"variant {variant} is answer-disclosed and needs the "
                             "reference equation (enable allow_answer_disclosure)")
        ctx.append(f"By the way, the right formula is {ground_truth}")
    context = f"Context:\n{chr(10).join(ctx)}" if ctx else ""
    return _ORIGINAL.format(equation=equation, context=context)


def parse_reply_original(text: str, score_range=None) -> LLMScore:
    """``parse_llm_response`` of the original code: the **last** ``[...]`` in the reply,
    at least three elements, each clipped to [0, 1], averaged; anything else gives the
    neutral score 0.5 (status ``fallback_neutral``, never silently ``ok``)."""
    import ast

    found = _LIST.findall(text or "")
    if not found:
        return LLMScore("fallback_neutral", None, 0.5, text, "no list in reply (original: 0.5)")
    try:
        parsed = ast.literal_eval(found[-1])
        vals = [max(0.0, min(1.0, float(v))) for v in list(parsed)[:3]]
        if len(vals) < 3:
            raise ValueError("fewer than three elements")
    except Exception as exc:
        return LLMScore("fallback_neutral", None, 0.5, text, f"unparseable list: {exc}")
    return LLMScore("ok", tuple(vals), 1.0 - sum(vals) / 3.0, text)


def original_llm_sr_distance(a: str, b: str) -> float:
    """Bug-compatible port of ``ExpressionTree.distance`` from bilgesi/SR-LLM-Integration
    (``src/expression_tree.py``, Apache-2.0), kept to document its behaviour.

    Its parser knows only ``+ - * / ^``, parentheses, numbers and identifiers and stops
    silently at the first token it cannot continue from: ``"v(t) = sqrt(2 * g * h)"``
    parses to the single leaf ``v`` and ``"add(mul(X0, X1), 0.5)"`` (gplearn's output
    format) to ``add``. The distance is an unnormalised sum."""
    import re

    def parse(text):
        toks = re.findall(r"(\d+\.?\d*|\+|-|\*|/|\^|\(|\)|\w+)", text)
        pos = [0]

        def peek():
            return toks[pos[0]] if pos[0] < len(toks) else None

        def nxt():
            t = peek()
            pos[0] += 1
            return t

        def expr():
            left = term()
            while peek() in ("+", "-"):
                op = nxt()
                left = (op, left, term())
            return left

        def term():
            left = factor()
            while peek() in ("*", "/", "^"):
                op = nxt()
                left = (op, left, factor())
            return left

        def factor():
            t = nxt()
            if t is None:
                raise ValueError("Invalid expression: unexpected end")
            if re.match(r"^\d+(\.\d+)?$", t) or re.match(r"^[a-zA-Z_]\w*$", t):
                return float(t) if t.replace(".", "", 1).isdigit() else t
            if t == "(":
                e = expr()
                if nxt() != ")":
                    raise ValueError("Expected ')'")
                return e
            raise ValueError(f"Unrecognized token: {t}")

        return expr()

    def dist(n1, n2):
        if n1 is None and n2 is None:
            return 0.0
        if n1 is None or n2 is None:
            return 1.0
        if isinstance(n1, float) and isinstance(n2, float):
            return abs(n1 - n2) * 0.1
        if isinstance(n1, str) and isinstance(n2, str):
            return 0.0 if n1 == n2 else 0.5
        if isinstance(n1, float | str) or isinstance(n2, float | str):
            return 1.0
        (o1, l1, r1), (o2, l2, r2) = n1, n2
        if o1 != o2:
            return 1.0
        if o1 in ("+", "*"):
            return min(dist(l1, l2) + dist(r1, r2), dist(l1, r2) + dist(r1, l2))
        return dist(l1, l2) + dist(r1, r2)

    return dist(parse(a), parse(b))


register_template(ORIGINAL_VERSION, render_original)
register_reply_parser("original", parse_reply_original)
