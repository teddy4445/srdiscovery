"""Expand a study into concrete, reproducibly identified trials."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from .._seeding import derive_seed, seed_plan, stable_hash
from ..plugins import registry
from ..systems.catalog import ProblemSpec, load_problem
from .spec import StudySpec, StudyValidationError
from .store import sha256_file


@dataclass
class Trial:
    trial_id: str
    index: int
    condition: dict[str, Any]
    seed: int
    data_condition_id: str
    seeds: dict[str, int]
    required: bool = True
    planned_status: str = "planned"  # "planned" | "unavailable"
    reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "index": self.index,
            "condition": self.condition,
            "seed": self.seed,
            "data_condition_id": self.data_condition_id,
            "seeds": self.seeds,
            "required": self.required,
            "planned_status": self.planned_status,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Trial:
        return cls(**d)


@dataclass
class DataCondition:
    data_condition_id: str
    problem: str
    noise: float
    seed: int
    overrides: dict[str, Any]
    seeds: dict[str, int]
    split_policy: str
    split_fractions: dict[str, float]
    noise_type: str = "target"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class TrialPlan:
    spec: StudySpec
    trials: list[Trial]
    data_conditions: dict[str, DataCondition]
    problems: dict[str, ProblemSpec]
    source_fingerprints: dict[str, str] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.trials:
            out[t.planned_status] = out.get(t.planned_status, 0) + 1
        return out


def _resolve_split(spec: StudySpec, problem: ProblemSpec) -> tuple[str, dict]:
    policy = spec.split
    if policy == "auto":
        policy = problem.split.get("policy", "grouped" if problem.kind == "trajectory" else "random_rows")
    fractions = spec.split_fractions or problem.split.get("fractions") or {
        "train": 0.6, "validation": 0.2, "test": 0.2}
    return policy, dict(fractions)


def resolve_workflow(spec: StudySpec, cond: dict, problem: ProblemSpec) -> str:
    wf = cond.get("workflow", spec.workflow)
    if wf == "auto":
        return "direct" if problem.kind == "tabular" else "dynamics"
    return wf


_AXIS_WORKFLOWS = {"knowledge": ("feature_group_search",), "observation": ("partial_observability",),
                   "reconstruction": ("partial_observability",),
                   "teacher": ("output_distillation", "activation_distillation"),
                   "target_mode": ("output_distillation",), "objective": ("direct",),
                   "representation": ("graph",), "enrichment": ("generative_enrichment",),
                   "retained_frames": ("generative_enrichment",)}


def _check_workflow_axes(spec: StudySpec, problems: dict[str, ProblemSpec]) -> list[str]:
    errs = []
    wfs = set()
    for pid, p in problems.items():
        for w in spec.matrix.get("workflow", (spec.workflow,)):
            wf = resolve_workflow(spec, {"workflow": w}, p)
            wfs.add(wf)
            if wf == "dynamics" and p.kind != "trajectory":
                errs.append(f"workflow 'dynamics' needs a trajectory problem ({pid})")
            if wf in ("feature_group_search", "output_distillation", "activation_distillation") and \
                    p.target is None:
                errs.append(f"workflow {wf!r} needs a problem with a scalar target ({pid})")
            if wf in ("closure", "generative_enrichment") and p.kind != "trajectory":
                errs.append(f"workflow {wf!r} needs a trajectory/field problem ({pid})")
            graph_mode = (spec.workflow_options.get("graph") or {}).get("mode")
            if wf == "graph" and p.kind != "trajectory" and p.generator != "graph_benchmark" \
                    and graph_mode != "tabular":
                errs.append(f"workflow {wf!r} needs a trajectory/field problem or "
                            f"workflow_options.graph.mode: tabular ({pid})")
            if wf == "partial_observability" and p.target is None:
                errs.append(f"workflow 'partial_observability' needs a target ({pid})")
            if "gaussian_hmm" in spec.matrix.get("reconstruction", ()) and p.kind != "trajectory":
                errs.append(f"reconstruction 'gaussian_hmm' needs ordered trajectories ({pid})")
    for v in spec.matrix.get("variant", ()):
        for w in wfs:
            declared = (spec.workflow_options.get(w, {}) or {}).get("variants", {}) or {}
            if w in ("direct", "dynamics") or v not in declared:
                errs.append(f"variant {v!r} must be declared in workflow_options.{w}.variants "
                            "(variants apply to workflow_options of non-direct workflows)")
    for axis, allowed in _AXIS_WORKFLOWS.items():
        if axis in spec.matrix and not wfs <= set(allowed):
            errs.append(f"matrix axis {axis!r} applies only to workflows {list(allowed)}; "
                        f"study resolves to {sorted(wfs)}")
    if "observation" in spec.matrix and "reconstruction" in spec.matrix:
        bad = [ex for ex in [{"observation": "full", "reconstruction": r}
                             for r in spec.matrix["reconstruction"] if r != "none"]
               if "full" in spec.matrix["observation"]
               and not any(set(e) <= set(ex) and all(ex[k] == v for k, v in e.items())
                           for e in spec.exclude)]
        if bad:
            errs.append("observation 'full' with a reconstruction arm is meaningless; exclude "
                        f"{bad}")
    return errs


def plan_study(spec: StudySpec) -> TrialPlan:
    """Resolve components, validate compatibility and expand paired arms."""
    errors: list[str] = []
    problems: dict[str, ProblemSpec] = {}
    fingerprints: dict[str, str] = {}
    for pid in spec.matrix["problem"]:
        try:
            p = load_problem(pid, start=spec.base_dir)
            problems[pid] = p
            fingerprints[pid] = sha256_file(p.source_path)[:16] if p.source_path else "inline"
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))
    engine_status: dict[str, tuple[bool, str | None]] = {}
    for eng in spec.matrix["engine"]:
        info = registry.info(eng)
        engine_status[eng] = (info.available, info.reason)
        if not info.available and eng not in spec.optional.get("engine", ()):
            errors.append(f"engine {eng!r} unavailable ({info.reason}); install its extra or list it "
                          "under optional.engine to record it as an unavailable arm")
    for pid, p in problems.items():
        policy, _ = _resolve_split(spec, p)
        if policy == "grouped" and p.kind != "trajectory" and not p.raw.get("grouped", False):
            errors.append(f"split 'grouped' needs trajectory/grouped data; {pid} is {p.kind}")
        if p.kind == "trajectory" and policy != "grouped":
            errors.append(f"{pid}: trajectories must use a grouped split (got {policy!r})")
        for eng, (ok, _) in engine_status.items():
            if any(set(ex) <= {"engine", "problem"} and ex.get("engine", eng) == eng
                   and ex.get("problem", pid) == pid for ex in spec.exclude):
                continue  # pair excluded by the study
            if ok:
                eo = {k: v for k, v in (spec.engine_options.get(eng) or {}).items()
                      if k != "budget"}
                caps = registry.create_engine(eng, eo).capabilities()
                if p.model_form not in caps.equation_forms:
                    errors.append(f"engine {eng!r} cannot fit model form {p.model_form!r} ({pid})")
    for cal in spec.matrix.get("calibration", (spec.calibration,)):
        if cal not in ("none", "rollout"):
            errors.append(f"unknown calibration {cal!r}")
    errors += _check_workflow_axes(spec, problems)
    teacher_status: dict[str, tuple[bool, str | None]] = {}
    from ..distillation.teachers import TEACHERS, teacher_available

    for t in spec.matrix.get("teacher", ()):
        if t not in TEACHERS:
            errors.append(f"unknown teacher {t!r}; known: {sorted(TEACHERS)}")
            continue
        teacher_status[t] = teacher_available(t)
        if not teacher_status[t][0] and t not in spec.optional.get("teacher", ()):
            errors.append(f"teacher {t!r} unavailable ({teacher_status[t][1]}); list it under "
                          "optional.teacher to record it as an unavailable arm")
    if errors:
        raise StudyValidationError(errors)

    axes = list(spec.matrix)
    combos = []
    for seed in spec.seeds:
        for values in itertools.product(*(spec.matrix[a] for a in axes)):
            cond = dict(zip(axes, values))
            if any(all(cond.get(k) == v for k, v in ex.items()) for ex in spec.exclude):
                continue
            combos.append((seed, cond))

    trials: list[Trial] = []
    dcs: dict[str, DataCondition] = {}
    for idx, (seed, cond) in enumerate(combos):
        p = problems[cond["problem"]]
        policy, fractions = _resolve_split(spec, p)
        overrides = dict(spec.problem_overrides.get(cond["problem"], {}))
        dkey = {"problem": cond["problem"], "noise": float(cond.get("noise", 0.0)), "seed": seed,
                "overrides": overrides, "source": fingerprints[cond["problem"]],
                "split": [policy, fractions]}
        if cond.get("noise_type", "target") != "target":  # keeps existing IDs stable
            dkey["noise_type"] = cond["noise_type"]
        dcid = "d-" + stable_hash(dkey, 12)
        dseeds = seed_plan(seed, dcid)
        if dcid not in dcs:
            dcs[dcid] = DataCondition(dcid, cond["problem"], float(cond.get("noise", 0.0)), seed,
                                      overrides, dseeds, policy, fractions,
                                      cond.get("noise_type", "target"))
        eng = cond["engine"]
        seeds = {**dseeds, "search": derive_seed(seed, "search")}
        wf = resolve_workflow(spec, cond, p)
        resolved = {
            "condition": cond, "data_condition": dcid, "seeds": seeds,
            "budget": spec.budget, "selection": spec.selection,
            "engine_options": spec.engine_options.get(eng, {}), "grammar": spec.grammar,
            "calibration": cond.get("calibration", spec.calibration),
            "include_time": spec.include_time, "profile": spec.profile,
            "workflow": wf, "workflow_options": spec.workflow_options.get(wf, {}),
        }
        if "observation" in cond and cond["observation"] != "full":
            resolved["mask"] = spec.masks[cond["observation"]]
        if cond.get("objective", "default") != "default":
            resolved["objective_config"] = spec.objectives[cond["objective"]]
        tid = "t-" + stable_hash(resolved, 12)
        ok, reason = engine_status[eng]
        optional = eng in spec.optional.get("engine", ())
        from ..systems.tabular_files import GENERATOR_AVAILABILITY

        if ok and p.generator in GENERATOR_AVAILABILITY:
            d_ok, d_reason = GENERATOR_AVAILABILITY[p.generator](
                {**p.parameters, **spec.problem_overrides.get(cond["problem"], {})})
            if not d_ok:
                ok, reason, optional = False, d_reason, True
        if ok and "teacher" in cond and not teacher_status[cond["teacher"]][0]:
            ok, reason = False, teacher_status[cond["teacher"]][1]
            optional = True
        trials.append(Trial(tid, idx, cond, seed, dcid, seeds, required=not optional,
                            planned_status="planned" if ok else "unavailable",
                            reason=None if ok else reason))
    ids = [t.trial_id for t in trials]
    if len(set(ids)) != len(ids):
        raise StudyValidationError(["duplicate trial conditions after expansion"])
    return TrialPlan(spec, trials, dcs, problems, fingerprints)
