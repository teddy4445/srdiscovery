"""Versioned prompt templates for LLM plausibility scoring.

Context variants (A-H, after Taheri et al. 2026): A baseline; B adds
column descriptions; C adds an experiment description; D adds the ground-truth
equation; E = B+C; F = B+D; G = C+D; H = B+C+D. Variants that include the
ground truth (D, F, G, H) are **answer-disclosed** and must be enabled
explicitly.

The wording is versioned: ``"default-v1"`` is built in; other wordings are registered
with ``register_template`` (``render(equation, parts, *, target, columns, experiment,
ground_truth, variant) -> str``), for example by extension packages that need a verbatim
prompt from a published code base.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PROMPT_VERSION = "default-v1"
TEMPLATES: dict = {}


def register_template(version: str, render) -> None:
    """Register a prompt wording under ``version`` (used in prompt IDs and cache keys)."""
    TEMPLATES[version] = render


def _known_version(version: str) -> bool:
    if version not in TEMPLATES and version != PROMPT_VERSION:
        from ...plugins import load_extensions

        load_extensions()
    return version == PROMPT_VERSION or version in TEMPLATES

VARIANT_PARTS = {
    "A": (), "B": ("columns",), "C": ("experiment",), "D": ("ground_truth",),
    "E": ("columns", "experiment"), "F": ("columns", "ground_truth"),
    "G": ("experiment", "ground_truth"), "H": ("columns", "experiment", "ground_truth"),
}

_HEADER = (
    "You are a physicist reviewing a candidate equation produced by symbolic regression.\n"
    "Rate it on three criteria, each on a scale from 0 (worst) to 1 (best):\n"
    "1. dimensional consistency, 2. simplicity, 3. physical realism.\n"
    "Reply with exactly one line: ### [c1, c2, c3]\n"
)


@dataclass(frozen=True)
class PromptTemplate:
    variant: str = "A"
    version: str = PROMPT_VERSION

    def __post_init__(self) -> None:
        if self.variant not in VARIANT_PARTS:
            raise ValueError(f"prompt variant must be one of {sorted(VARIANT_PARTS)}")
        if not _known_version(self.version):
            raise ValueError(f"unknown prompt version {self.version!r}; registered: "
                             f"{[PROMPT_VERSION, *sorted(TEMPLATES)]}")

    @property
    def prompt_id(self) -> str:
        return f"plausibility/{self.variant}/{self.version}"

    @property
    def answer_disclosed(self) -> bool:
        return "ground_truth" in VARIANT_PARTS[self.variant]

    def render(self, equation: str, *, target: str, columns: Mapping[str, str] | None = None,
               experiment: str | None = None, ground_truth: str | None = None) -> str:
        parts = VARIANT_PARTS[self.variant]
        if self.version != PROMPT_VERSION:
            return TEMPLATES[self.version](equation, parts, target=target, columns=columns,
                                           experiment=experiment, ground_truth=ground_truth,
                                           variant=self.variant)
        lines = [_HEADER, f"Candidate equation: {target} = {equation}"]
        if "columns" in parts:
            if not columns:
                raise ValueError(f"variant {self.variant} needs column descriptions")
            lines.append("Variables: " + "; ".join(f"{k}: {v}" for k, v in columns.items()))
        if "experiment" in parts:
            if not experiment:
                raise ValueError(f"variant {self.variant} needs an experiment description")
            lines.append(f"Experiment: {experiment}")
        if "ground_truth" in parts:
            if not ground_truth:
                raise ValueError(f"variant {self.variant} is answer-disclosed and needs the "
                                 "reference equation (enable allow_answer_disclosure)")
            lines.append(f"Known correct equation: {ground_truth}")
        return "\n".join(lines) + "\n"
