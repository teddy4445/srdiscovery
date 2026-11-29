"""Dynamical SR: recover an ODE right-hand side from trajectories.

Protocol
--------
1. Estimate time derivatives *per trajectory* (no cross-trajectory fitting).
2. Search each state's RHS on ``train`` trajectories; select on ``validation``
   trajectories (grouped split, so no trajectory spans partitions).
3. Optionally recalibrate coefficients by rollout on ``train`` trajectories.
4. Evaluate on held-out ``test`` trajectories, reporting derivative fit
   (scope ``derivative_label``) separately from rollout accuracy (scope
   ``rollout``). Reference laws are used only for structure metrics.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np

from .._seeding import derive_seed
from ..data.schema import ObservationSet, VariableSpec
from ..data.split import SplitPlan
from ..dynamics.calibration import CoefficientCalibrator
from ..dynamics.operators import DifferentialOperator
from ..evaluation.prediction import MetricRecord, prediction_metrics
from ..evaluation.rollout import rollout_metrics
from ..evaluation.structure import structure_metrics
from ..expressions.ast import Expr
from ..expressions.models import EquationModel, EquationSystem
from ..plugins import registry
from ..search.objectives import ErrorComplexityObjective
from ..search.protocol import CandidateEvaluator, ScoringContext, SearchProblem
from .direct import DiscoveryResult, SearchSettings, _cost_metrics, select_candidate


def derivative_name(state: str) -> str:
    return f"d_{state}"


def add_derivatives(obs: ObservationSet, states: Sequence[str],
                    operator: DifferentialOperator) -> ObservationSet:
    batch = obs.trajectories(states)
    index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
    out = obs
    for s in states:
        d = np.full(len(obs), np.nan)
        for tr in batch:
            rows = [index[sid] for sid in tr.sample_ids.tolist()]
            d[rows] = operator.apply(tr.t, tr.states[s])
        units = obs.var(s).units
        tu = obs.var(obs.time).units if obs.time else "unknown"
        out = out.with_column(
            VariableSpec(derivative_name(s), "target", f"d{s}/dt",
                         f"{units}/{tu}" if units != "unknown" else "unknown"),
            d, origin="derived", transform=operator.operator_id, source=[s, obs.time or "t"])
    return out


def next_name(state: str) -> str:
    return f"next_{state}"


def prepare_targets(obs: ObservationSet, states: Sequence[str], model_form: str,
                    op: DifferentialOperator, tau: float | None):
    """Return (data, targets, valid_rows, extra_inputs) for the requested model form.

    * ``ode_rhs`` – per-trajectory derivative targets;
    * ``delay`` – derivative targets plus ``<state>_lag`` inputs interpolated within
      each trajectory, with constant history equal to the first observed value;
    * ``discrete_map`` – next-step targets ``x[k+1]`` (last row of each run excluded).
    """
    from ..dynamics.discrete import lagged_series

    valid = np.ones(len(obs), bool)
    if model_form in ("ode_rhs", "delay"):
        data = add_derivatives(obs, states, op)
        targets = {s: derivative_name(s) for s in states}
        extra: list[str] = []
        if model_form == "delay":
            if tau is None:
                raise ValueError("delay model form needs tau")
            batch = obs.trajectories(states)
            index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
            for s in states:
                lag = np.full(len(obs), np.nan)
                for tr in batch:
                    rows = [index[x] for x in tr.sample_ids.tolist()]
                    lag[rows] = lagged_series(tr.t, tr.states[s], tau, history=tr.states[s][0])
                data = data.with_column(VariableSpec(f"{s}_lag", "input", f"{s}(t - tau)",
                                                     obs.var(s).units), lag, origin="derived",
                                        transform=f"lag:tau={tau:g}:constant_history",
                                        source=[s, obs.time or "t"])
                extra.append(f"{s}_lag")
        return data, targets, valid, extra
    if model_form == "discrete_map":
        batch = obs.trajectories(states)
        index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
        data = obs
        for s in states:
            nxt = np.full(len(obs), np.nan)
            for tr in batch:
                rows = [index[x] for x in tr.sample_ids.tolist()]
                nxt[rows[:-1]] = tr.states[s][1:]
                valid[rows[-1]] = False
            data = data.with_column(VariableSpec(next_name(s), "target", f"{s}[k+1]",
                                                 obs.var(s).units), np.nan_to_num(nxt),
                                    origin="derived", transform="shift:+1", source=[s])
        return data, {s: next_name(s) for s in states}, valid, []
    raise ValueError(f"unsupported model form {model_form!r}")


def run_dynamics(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    states: Sequence[str] | None = None,
    settings: SearchSettings | None = None,
    evaluator: CandidateEvaluator | None = None,
    include_time: bool = False,
    derivative_method: str = "central2",
    calibration: str = "none",
    solver: Mapping | None = None,
    reference: Mapping[str, Expr] | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.05,
    model_form: str = "ode_rhs",
    tau: float | None = None,
) -> DiscoveryResult:
    t0 = time.perf_counter()
    settings = settings or SearchSettings()
    if obs.layout != "trajectory":
        raise ValueError("dynamics workflow requires trajectory-structured observations")
    if split.unit != "group":
        raise ValueError("dynamics workflow requires a grouped (whole-trajectory) split")
    split.check_covers(obs)
    states = list(states) if states is not None else obs.ids_with_role("state")
    op = DifferentialOperator(method=derivative_method)
    data, targets, valid, extra = prepare_targets(obs, states, model_form, op, tau)
    inputs = states + extra + ([obs.time] if include_time and obs.time else [])
    m_tr, m_va, m_te = (split.mask(data, p) & valid for p in ("train", "validation", "test"))
    has_val = bool(m_va.any())
    evaluator_used = evaluator or ErrorComplexityObjective(
        parsimony=float(settings.engine_options.get("parsimony", 1e-3)))
    candidate_sets, selected, equations = {}, {}, {}
    total_evals = 0
    for s in states:
        y = data.columns[targets[s]]
        problem = SearchProblem(
            train=data.bindings(inputs, m_tr), y_train=y[m_tr], variables=tuple(inputs),
            target=targets[s],
            validation=data.bindings(inputs, m_va) if has_val else None,
            y_validation=y[m_va] if has_val else None, grammar=settings.grammar,
            model_form=model_form, units={v: data.var(v).units for v in inputs},
        )
        engine = registry.create_engine(settings.engine, settings.engine_options)
        cs = engine.search(problem, settings.budget, seed=derive_seed(settings.seed, "search", s),
                           evaluator=evaluator)
        val_ctx = (ScoringContext(problem.validation, problem.y_validation, "validation",
                                  settings.grammar, problem) if has_val else None)
        idx = select_candidate(cs, val_ctx, evaluator_used, settings.selection)
        candidate_sets[s], selected[s] = cs, idx
        total_evals += int(cs.budget_used.get("evaluations", 0))
        dom = {v: (float(np.min(data.columns[v][m_tr])), float(np.max(data.columns[v][m_tr])))
               for v in inputs}
        equations[s] = EquationModel(
            expression=cs.candidates[idx].expression, target=s, variables=tuple(inputs),
            model_form=model_form, units={v: data.var(v).units for v in inputs}, domain=dom,
            metadata={"engine": cs.engine, "coupling_mode": cs.coupling_mode,
                      "raw": cs.candidates[idx].raw, "derivative_target": targets[s],
                      "derivative_operator": op.to_dict(), "fitted_on": "train",
                      "selected_on": "validation" if has_val else "train"},
        )
    system = EquationSystem(
        states=tuple(states), equations=equations, time_variable=obs.time or "t",
        model_form=model_form, exogenous=tuple(extra),
        units={s: obs.var(s).units for s in states},
        metadata={"engine": settings.engine, "seed": settings.seed, "tau": tau,
                  "structure_fit": ("next-step regression" if model_form == "discrete_map"
                                    else "derivative regression") + " on train trajectories"},
    )
    details: dict = {"derivative_operator": op.to_dict(), "solver": dict(solver or {}),
                     "model_form": model_form, "tau": tau}
    batch = data.trajectories(states)
    groups = {p: set(split.ids(p)) for p in ("train", "validation", "test")}
    trajs = {p: [tr for tr in batch if tr.group_id in groups[p]] for p in groups}
    if calibration == "rollout" and model_form != "ode_rhs":
        raise ValueError("rollout calibration is implemented for ODE right-hand sides only")
    if calibration == "rollout":
        cal = CoefficientCalibrator().fit(system, trajs["train"],
                                          seed=derive_seed(settings.seed, "calibration"))
        system = cal.model
        details["calibration"] = {"method": "rollout", "partition": "train", **cal.to_dict()}
    elif calibration != "none":
        raise ValueError(f"unknown calibration {calibration!r}")
    else:
        details["calibration"] = {"method": "none"}

    metrics: list[MetricRecord] = []
    for part, mask in (("train", m_tr), ("validation", m_va), ("test", m_te)):
        if not mask.any():
            continue
        b = data.bindings(inputs, mask)
        for s in states:
            if model_form == "discrete_map":
                scope, src = "next_step_label", "observed_next_state"
            else:
                scope, src = "derivative_label", f"finite_difference:{op.method}"
            metrics += prediction_metrics(
                system.equations[s].evaluate(b), data.columns[targets[s]][mask],
                split=part, target=targets[s], scope=scope, reference_source=src)
    rollout_detail = {}
    for part in ("validation", "test"):
        if trajs[part]:
            if model_form == "ode_rhs":
                recs, per = rollout_metrics(system, trajs[part], split=part, solver=solver)
            elif model_form == "discrete_map":
                from ..evaluation.rollout import discrete_rollout_metrics

                recs, per = discrete_rollout_metrics(system, trajs[part], split=part)
            else:
                from ..evaluation.rollout import delay_rollout_metrics

                recs, per = delay_rollout_metrics(system, trajs[part], split=part, tau=tau)
            metrics += recs
            rollout_detail[part] = per
    details["rollout"] = rollout_detail
    struct = {}
    if m_te.any():
        domain = data.bindings(inputs, m_te)
        for s in states:
            ref = (reference or {}).get(s)
            recs, det = structure_metrics(system.equations[s].expression, ref, domain, target=s,
                                          split="test", reference_source=reference_source,
                                          rtol=structure_rtol)
            metrics += recs
            struct[s] = det
    details["structure"] = struct
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(system.complexity(), runtime, total_evals, "system")
    return DiscoveryResult(
        kind="dynamics", model=system, candidate_sets=candidate_sets, selected=selected, split=split,
        metrics=metrics, settings=settings, details=details, data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs),
                 "n_trajectories": len(batch), "variables": [v.to_dict() for v in data.variables],
                 "lineage": data.lineage.to_dict()},
        runtime_seconds=runtime,
    )
