"""Deprecated names kept as aliases for one release, with a ``FutureWarning``.

Every rename made when features were moved to capability names is listed here; lookups
go through ``resolve``, study files through ``normalize_study``.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

#: kind -> {old name: new name}
ALIASES: dict[str, dict[str, str]] = {
    "workflow": {"scimed": "feature_group_search", "ried": "partial_observability",
                 "diffusion": "generative_enrichment"},
    "engine": {"symbolic_pinn": "pinn_sr"},
    "enrichment_arm": {"ldm": "generative", "physldm": "generative_physics",
                       "ldm_synthetic_only": "generative_only",
                       "physldm_synthetic_only": "generative_physics_only"},
    "gate_rule": {"reference_code": "t_test_or_consensus"},
    "loss": {"scimed_reference": "mse_mae_max", "scimed_robust": "mixed_norm"},
    "architecture": {"paper": "gcn"},
    "delta_variant": {"section_3.5": "loose", "appendix_reference_code": "strict"},
    "prompt_version": {"reconstructed-v1": "default-v1"},
}


def resolve(kind: str, name: Any, *, stacklevel: int = 3) -> Any:
    """Return the current name for ``name`` (warning once per call site if it is old)."""
    if not isinstance(name, str):
        return name
    new = ALIASES.get(kind, {}).get(name)
    if new is None:
        return name
    warnings.warn(f"{kind} {name!r} is deprecated; use {new!r}", FutureWarning,
                  stacklevel=stacklevel)
    return new


def normalize_study(data: dict) -> dict:
    """Rewrite deprecated names in a raw study mapping (returns a copy)."""
    if not isinstance(data, dict):
        return data
    d = copy.deepcopy(data)

    def _fix_options(opts: Any) -> None:
        if not isinstance(opts, dict):
            return
        for key, kind in (("gate_rule", "gate_rule"), ("loss", "loss"),
                          ("architecture", "architecture"), ("delta_variant", "delta_variant"),
                          ("prompt_version", "prompt_version"), ("enrichment", "enrichment_arm")):
            if key in opts:
                opts[key] = resolve(kind, opts[key], stacklevel=5)
        for v in opts.values():
            _fix_options(v)

    def _fix_scope(scope: dict) -> None:
        if "workflow" in scope:
            scope["workflow"] = resolve("workflow", scope["workflow"], stacklevel=5)
        m = scope.get("matrix")
        if isinstance(m, dict):
            for axis, kind in (("workflow", "workflow"), ("engine", "engine"),
                               ("enrichment", "enrichment_arm")):
                if isinstance(m.get(axis), list):
                    m[axis] = [resolve(kind, v, stacklevel=5) for v in m[axis]]
        for key in ("engines",):
            if isinstance(scope.get(key), list):
                scope[key] = [resolve("engine", v, stacklevel=5) for v in scope[key]]
        if isinstance(scope.get("engine_options"), dict):
            scope["engine_options"] = {resolve("engine", k, stacklevel=5): v
                                       for k, v in scope["engine_options"].items()}
        if isinstance(scope.get("workflow_options"), dict):
            scope["workflow_options"] = {resolve("workflow", k, stacklevel=5): v
                                         for k, v in scope["workflow_options"].items()}
            _fix_options(scope["workflow_options"])
        if isinstance(scope.get("objectives"), dict):
            _fix_options(scope["objectives"])
        for ex in scope.get("exclude", []) or []:
            if isinstance(ex, dict):
                for axis, kind in (("workflow", "workflow"), ("engine", "engine"),
                                   ("enrichment", "enrichment_arm")):
                    if axis in ex:
                        ex[axis] = resolve(kind, ex[axis], stacklevel=5)

    _fix_scope(d)
    for prof in (d.get("profiles") or {}).values():
        if isinstance(prof, dict):
            _fix_scope(prof)
    return d
