"""Study specifications: loading, profile resolution and validation."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

STUDY_SCHEMA_VERSION = 1
#: Study profiles are named variants of a study (``profiles: {name: overrides}``);
#: names are free-form slugs (e.g. smoke / reference / full).
PROFILE_RE = r"[a-z][a-z0-9_-]*"
#: Matrix axes the planner can execute. Others fail validation with a
#: pointer to the work package that will add them.
SUPPORTED_AXES = ("problem", "noise", "engine", "calibration", "selection_policy", "workflow",
                  "observation", "reconstruction", "knowledge", "teacher", "target_mode",
                  "objective", "representation", "enrichment", "retained_frames", "noise_type",
                  "train_fraction", "variant")
WORKFLOWS = ("auto", "direct", "dynamics", "feature_group_search", "partial_observability",
             "output_distillation", "activation_distillation", "graph", "closure",
             "generative_enrichment")
#: Axes reserved for later work packages (rejected with a pointer).
FUTURE_AXES: dict[str, str] = {}
TOP_KEYS = {
    "schema_version", "study_id", "description", "profile", "profiles", "problem", "seeds",
    "matrix", "exclude", "split", "budget", "engine_options", "selection", "metrics", "optional",
    "problem_overrides", "calibration", "grammar", "include_time", "workflow",
    "workflow_options", "masks", "objectives", "max_trial_seconds", "revision",
}
SPLIT_POLICIES = ("auto", "random_rows", "grouped", "grouped_by_experiment", "temporal")


class StudyValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("invalid study specification:\n  - " + "\n  - ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class StudySpec:
    study_id: str
    seeds: tuple[int, ...]
    matrix: dict[str, tuple[Any, ...]]
    raw: dict[str, Any]
    profile: str = "smoke"
    source_path: str | None = None
    exclude: tuple[dict, ...] = ()
    split: str = "auto"
    split_fractions: dict[str, float] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    engine_options: dict[str, dict] = field(default_factory=dict)
    selection: dict[str, Any] = field(default_factory=dict)
    optional: dict[str, tuple] = field(default_factory=dict)
    problem_overrides: dict[str, dict] = field(default_factory=dict)
    grammar: dict[str, Any] = field(default_factory=dict)
    calibration: str = "none"
    include_time: bool = False
    max_trial_seconds: float | None = None
    workflow: str = "auto"
    workflow_options: dict[str, dict] = field(default_factory=dict)
    masks: dict[str, dict] = field(default_factory=dict)
    objectives: dict[str, dict] = field(default_factory=dict)

    @property
    def base_dir(self) -> Path | None:
        return Path(self.source_path).parent if self.source_path else None

    def resolved(self) -> dict[str, Any]:
        """Fully resolved study (profile merged) for ``resolved_study.yaml``."""
        out = copy.deepcopy(self.raw)
        out.pop("profiles", None)
        out["profile"] = self.profile
        out["matrix"] = {k: list(v) for k, v in self.matrix.items()}
        out["seeds"] = list(self.seeds)
        out["budget"] = dict(self.budget)
        out["split"] = {"policy": self.split, "fractions": dict(self.split_fractions)}
        out["selection"] = dict(self.selection)
        out["calibration"] = self.calibration
        out.pop("problem", None)
        return out


def _deep_merge(a: dict, b: Mapping) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_study_dict(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise StudyValidationError([f"{path}: top level must be a mapping"])
    from .._deprecations import normalize_study

    return normalize_study(data)


def validate_study_dict(data: Mapping, *, profile: str | None = None) -> list[str]:
    """Structural validation (no component resolution)."""
    errs: list[str] = []
    if data.get("schema_version") != STUDY_SCHEMA_VERSION:
        errs.append(f"schema_version must be {STUDY_SCHEMA_VERSION}")
    unknown = set(data) - TOP_KEYS
    if unknown:
        errs.append(f"unknown top-level keys: {sorted(unknown)}")
    sid = data.get("study_id")
    if not isinstance(sid, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", sid):
        errs.append("study_id must be a lowercase slug ([a-z0-9_.-])")
    seeds = data.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        errs.append("seeds must be a non-empty list of integers")
    elif len(set(seeds)) != len(seeds):
        errs.append("seeds must be unique")
    prof = profile or data.get("profile", "smoke")
    if not isinstance(prof, str) or not re.fullmatch(PROFILE_RE, prof):
        errs.append("profile must be a lowercase slug")
    profiles = data.get("profiles", {}) or {}
    if not isinstance(profiles, dict) or any(
            not re.fullmatch(PROFILE_RE, str(k)) for k in profiles):
        errs.append("profiles must map lowercase slugs to overrides")
    matrix = data.get("matrix", {}) or {}
    if not isinstance(matrix, dict):
        errs.append("matrix must be a mapping of axis -> list of values")
        matrix = {}
    if "problem" not in matrix and "problem" not in data:
        errs.append("a problem must be given (top-level 'problem' or matrix axis 'problem')")
    if "problem" in matrix and "problem" in data:
        errs.append("give 'problem' either at top level or as a matrix axis, not both")
    if isinstance(matrix.get("knowledge"), str) and matrix["knowledge"] == "all":
        from ..workflows.feature_groups import knowledge_combinations

        matrix = {**matrix, "knowledge": knowledge_combinations()}
    if data.get("workflow", "auto") not in WORKFLOWS:
        errs.append(f"workflow must be one of {WORKFLOWS}")
    for w in matrix.get("workflow", []) if isinstance(matrix.get("workflow"), list) else []:
        if w not in WORKFLOWS:
            errs.append(f"unknown workflow {w!r} in matrix")
    masks = data.get("masks", {}) or {}
    for mid, m in masks.items():
        if mid == "full" or not isinstance(m, dict) or not m.get("hidden"):
            errs.append(f"mask {mid!r} must be a mapping with a non-empty 'hidden' list "
                        "('full' is reserved for the full-information control)")
    for v in matrix.get("observation", []) if isinstance(matrix.get("observation"), list) else []:
        if v != "full" and v not in masks:
            errs.append(f"observation {v!r} is neither 'full' nor defined under masks")
    objectives = data.get("objectives", {}) or {}
    for v in matrix.get("objective", []) if isinstance(matrix.get("objective"), list) else []:
        if v != "default" and v not in objectives:
            errs.append(f"objective {v!r} is neither 'default' nor defined under objectives")
    for k, o in objectives.items():
        kind = o.get("kind", "llm") if isinstance(o, dict) else None
        if kind not in ("llm", "units"):
            errs.append(f"objective {k!r}: kind must be 'llm' or 'units'")
        elif kind == "units" and o.get("mode", "soft") not in ("hard", "soft"):
            errs.append(f"objective {k!r}: unit prior mode must be 'hard' or 'soft'")
        elif kind == "units" and o.get("constant_policy", "dimensionless") not in (
                "dimensionless", "scale", "free"):
            errs.append(f"objective {k!r}: constant_policy must be dimensionless, scale or free")
    for k in matrix.get("knowledge", []) if isinstance(matrix.get("knowledge"), list) else []:
        if not (isinstance(k, str) and len(k) == 5 and set(k) <= {"0", "1"}):
            errs.append(f"knowledge value {k!r} must be a 5-character 0/1 string (or use 'all')")
    for axis, values in matrix.items():
        if axis in FUTURE_AXES:
            errs.append(f"matrix axis {axis!r} is not implemented yet; planned in {FUTURE_AXES[axis]}")
        elif axis not in SUPPORTED_AXES:
            errs.append(f"unknown matrix axis {axis!r}; supported: {list(SUPPORTED_AXES)}")
        if not isinstance(values, list) or not values:
            errs.append(f"matrix axis {axis!r} must be a non-empty list")
        elif len({repr(v) for v in values}) != len(values):
            errs.append(f"matrix axis {axis!r} has duplicate values")
    for v in matrix.get("noise_type", []) if isinstance(matrix.get("noise_type"), list) else []:
        from ..systems.catalog import NOISE_TYPES

        if v not in NOISE_TYPES:
            errs.append(f"noise_type {v!r} must be one of {list(NOISE_TYPES)}")
    for v in matrix.get("train_fraction", []) if isinstance(matrix.get("train_fraction"),
                                                             list) else []:
        if not isinstance(v, int | float) or not 0 < v <= 1:
            errs.append(f"train_fraction {v!r} must be a number in (0, 1]")
    for k in (data.get("workflow_options") or {}):
        if k not in WORKFLOWS:
            errs.append(f"workflow_options key {k!r} is not a workflow; known: {list(WORKFLOWS)}")
    mts = data.get("max_trial_seconds")
    if mts is not None and (not isinstance(mts, int | float) or mts <= 0):
        errs.append("max_trial_seconds must be a positive number")
    probs = matrix.get("problem", []) if isinstance(matrix.get("problem"), list) else []
    for k, v in (data.get("problem_overrides", {}) or {}).items():
        if not isinstance(v, dict):
            errs.append(f"problem_overrides must map problem IDs to parameter mappings; "
                        f"got {k!r}: {v!r}")
        elif probs and k not in probs:
            errs.append(f"problem_overrides key {k!r} is not a problem in the matrix")
    for i, ex in enumerate(data.get("exclude", []) or []):
        if not isinstance(ex, dict) or not ex:
            errs.append(f"exclude[{i}] must be a non-empty mapping")
            continue
        for k, v in ex.items():
            if k not in matrix:
                errs.append(f"exclude[{i}] refers to unknown axis {k!r}")
            elif v not in matrix[k]:
                errs.append(f"exclude[{i}] value {v!r} not in matrix axis {k!r}")
    split = data.get("split", "auto")
    policy = split.get("policy", "auto") if isinstance(split, dict) else split
    if policy not in SPLIT_POLICIES:
        errs.append(f"split policy must be one of {SPLIT_POLICIES}")
    if isinstance(split, dict):
        fr = split.get("fractions", {})
        if fr and (set(fr) - {"train", "validation", "test"} or any(
                not isinstance(v, int | float) or v < 0 for v in fr.values())):
            errs.append("split fractions must map train/validation/test to non-negative numbers")
        if fr and not fr.get("test"):
            errs.append("studies require an outer test partition (split.fractions.test > 0)")
    sel = data.get("selection", {}) or {}
    if sel.get("partition", "validation") not in ("validation", "train"):
        errs.append("selection.partition must be 'validation' or 'train' (never the outer test)")
    if "policy" in sel and sel["policy"] not in ("pareto_error_complexity", "best_validation",
                                                  "best_train"):
        errs.append(f"unknown selection policy {sel['policy']!r}")
    budget = data.get("budget", {}) or {}
    from ..search.protocol import SearchBudget

    try:
        SearchBudget.from_dict(budget)
    except (TypeError, ValueError) as exc:
        errs.append(f"budget: {exc}")
    if data.get("calibration", "none") not in ("none", "rollout"):
        errs.append("calibration must be 'none' or 'rollout'")
    for k, v in (data.get("optional", {}) or {}).items():
        if k not in matrix:
            errs.append(f"optional refers to unknown axis {k!r}")
        elif not isinstance(v, list):
            errs.append(f"optional[{k!r}] must be a list")
        # values absent from the (profile-merged) matrix are allowed: an arm that is
        # optional in a full profile may be dropped by a reduced one
    return errs


def _expand_seeds(d: dict) -> dict:
    """``seeds: N`` (an integer) means the N seeds 1..N."""
    d = dict(d)
    if isinstance(d.get("seeds"), int) and not isinstance(d["seeds"], bool) and d["seeds"] > 0:
        d["seeds"] = list(range(1, d["seeds"] + 1))
    if isinstance(d.get("profiles"), dict):
        d["profiles"] = {k: _expand_seeds(v) if isinstance(v, dict) else v
                         for k, v in d["profiles"].items()}
    return d


def load_study(source: str | Path | Mapping, *, profile: str | None = None,
               source_path: str | None = None) -> StudySpec:
    if isinstance(source, Mapping):
        from .._deprecations import normalize_study

        data = normalize_study(dict(source))
        path = str(Path(source_path).resolve()) if source_path else None
    else:
        path = str(Path(source).resolve())
        data = load_study_dict(source)
    data = _expand_seeds(data)
    errs = validate_study_dict(data, profile=profile)
    if errs:
        raise StudyValidationError(errs)
    prof = profile or data.get("profile", "smoke")
    merged = _deep_merge(data, (data.get("profiles") or {}).get(prof, {}) or {})
    raw_matrix = dict(merged.get("matrix") or {})
    if raw_matrix.get("knowledge") == "all":
        from ..workflows.feature_groups import knowledge_combinations

        raw_matrix["knowledge"] = knowledge_combinations()
        merged["matrix"] = raw_matrix
    matrix = {k: tuple(v) for k, v in raw_matrix.items()}
    if "problem" in merged:
        matrix = {"problem": (merged["problem"],), **matrix}
    matrix.setdefault("engine", ("native_gp",))
    matrix.setdefault("noise", (0.0,))
    split = merged.get("split", "auto")
    policy = split.get("policy", "auto") if isinstance(split, dict) else split
    if policy == "grouped_by_experiment":
        policy = "grouped"
    fractions = dict(split.get("fractions", {})) if isinstance(split, dict) else {}
    return StudySpec(
        study_id=merged["study_id"],
        seeds=tuple(merged["seeds"]),
        matrix=matrix,
        raw=merged,
        profile=prof,
        source_path=path,
        exclude=tuple(merged.get("exclude", []) or []),
        split=policy,
        split_fractions=fractions,
        budget=dict(merged.get("budget", {}) or {}),
        engine_options=dict(merged.get("engine_options", {}) or {}),
        selection=dict(merged.get("selection", {}) or {}),
        optional={k: tuple(v) for k, v in (merged.get("optional", {}) or {}).items()},
        problem_overrides=dict(merged.get("problem_overrides", {}) or {}),
        grammar=dict(merged.get("grammar", {}) or {}),
        calibration=merged.get("calibration", "none"),
        include_time=bool(merged.get("include_time", False)),
        max_trial_seconds=(float(merged["max_trial_seconds"])
                           if merged.get("max_trial_seconds") is not None else None),
        workflow=merged.get("workflow", "auto"),
        workflow_options=dict(merged.get("workflow_options", {}) or {}),
        masks=dict(merged.get("masks", {}) or {}),
        objectives=dict(merged.get("objectives", {}) or {}),
    )
