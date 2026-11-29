"""Closure discovery inside a known motion equation (e.g. a particle crossing an interface).

1. Smooth trajectories and differentiate by local least squares; detect
   interface entry ``t0`` and build event-relative time ``tau = max(0, t - t0)``.
2. Residual target: ``R = a_obs - [g'(y) - k(y) V]`` (measured acceleration minus
   the known gravity/buoyancy/drag model); search ``F_S(tau, V, dist, drho)`` on
   post-entry rows, with delayed activation ``H(tau)`` imposed by construction.
3. Objective ``J = NMSE_val + lambda_c * Omega + lambda_p * P_phys`` with
   ``P_phys = a_dim P_dim + a_far P_far + a_hom P_hom + a_diss P_diss``
   (``P_bounce`` is evaluated after calibration, not inside search).
4. Admissibility filter, then the lowest-complexity validation-Pareto candidate.
5. Bounded multi-start calibration of the selected family *and* of the
   Abaid-type entrainment baseline ``F_A = -c1 drho exp(-tau / c2)`` with the same
   protocol on training trajectories (simulated positions and velocities).
6. Held-out evaluation: rollout errors, event-class agreement, retention time
   error, coefficient spread, structural comparison with the synthetic law.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .._seeding import derive_seed
from ..data.schema import ObservationSet
from ..data.split import SplitPlan
from ..dynamics.events import density_profile, process_trajectory, smooth_and_differentiate
from ..evaluation.prediction import MetricRecord, prediction_metrics
from ..evaluation.structure import structure_metrics
from ..expressions.ast import Expr, set_constants
from ..expressions.evaluate import evaluate
from ..expressions.models import EquationModel
from ..expressions.parse import parse
from ..knowledge.units import infer_units
from ..plugins import registry
from ..search.objectives import ErrorComplexityObjective
from ..search.protocol import Candidate, ScoreBreakdown, ScoringContext, SearchProblem
from ..search.selection import ParetoArchive
from .direct import DiscoveryResult, SearchSettings, _cost_metrics

FEATURES = ("tau", "V", "dist", "drho")
UNITS = {"tau": "s", "V": "m/s", "dist": "m", "drho": "1", "R": "m/s^2"}


def known_acceleration(y, v, p: dict, rho2: np.ndarray | float):
    rho = density_profile(np.asarray(y, float), p["rho1"], rho2, p["href"], p["h"])
    frac = np.where(np.asarray(rho2) != p["rho1"], (rho - p["rho1"]) / (np.asarray(rho2) - p["rho1"]),
                    0.0)
    return p["g"] * (p["rho_p"] - rho) / p["rho_p"] - (p["k1"] + (p["k2"] - p["k1"]) * frac) * v


@dataclass
class ClosureObjective:
    """NMSE + weighted complexity + physical-admissibility penalties."""

    far_bindings: dict
    hom_bindings: dict
    r_scale: float
    parsimony: float = 2e-3
    weights: dict = field(default_factory=lambda: {"dim": 1.0, "far": 1.0, "hom": 1.0,
                                                   "diss": 0.5})
    lambda_p: float = 1.0
    objective_id: str = "closure_objective/v1"

    def penalties(self, e: Expr, bindings: dict) -> dict:
        P = {}
        P["dim"] = 0.0 if infer_units(e, UNITS, target="R").consistent else 1.0
        with np.errstate(all="ignore"):
            far = evaluate(e, self.far_bindings) if len(next(iter(self.far_bindings.values()))) else np.zeros(1)
            hom = evaluate(e, self.hom_bindings)
            b2 = dict(bindings)
            dv = 1e-3 * max(float(np.std(bindings["V"])), 1e-6)
            b2["V"] = bindings["V"] + dv
            slope = (evaluate(e, b2) - evaluate(e, bindings)) / dv
        P["far"] = float(np.nanmean(np.abs(far)) / self.r_scale) if np.all(np.isfinite(far)) else 1.0
        P["hom"] = float(np.nanmean(np.abs(hom)) / self.r_scale) if np.all(np.isfinite(hom)) else 1.0
        P["diss"] = float(np.mean(slope > 1e-9)) if np.all(np.isfinite(slope)) else 1.0
        return P

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown:
        base = ErrorComplexityObjective(self.parsimony).score(equation, context)
        if not base.valid:
            return base
        P = self.penalties(equation, dict(context.bindings))
        pphys = sum(self.weights.get(k, 0.0) * v for k, v in P.items())
        terms = {**base.terms, **{f"P_{k}": v for k, v in P.items()}, "P_phys": pphys}
        return ScoreBreakdown(base.total + self.lambda_p * pphys, terms=terms,
                              resources=base.resources)


def _prepare(obs: ObservationSet, p: dict, window: int, polyorder: int):
    rows = {k: np.full(len(obs), np.nan) for k in ("tau", "V", "dist", "R", "A")}
    index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
    info = {}
    from scipy.signal import savgol_filter

    for tr in obs.trajectories(["y"]):
        t, y = tr.t, tr.states["y"]
        ys, v = smooth_and_differentiate(t, y, window=window, polyorder=polyorder)
        a = savgol_filter(y, window, polyorder, deriv=2, delta=float(t[1] - t[0]))
        idx = np.array([index[s] for s in tr.sample_ids.tolist()])
        drho = float(obs.columns["drho"][idx[0]])
        rho2 = p["rho1"] + drho * p["rho_p"]
        inside = np.flatnonzero((ys >= p["href"] - p["h"] / 2) & (ys <= p["href"] + p["h"] / 2))
        t0 = float(t[inside[0]]) if inside.size else np.inf
        rows["tau"][idx] = np.maximum(0.0, t - t0)
        rows["V"][idx] = v
        rows["dist"][idx] = ys - p["href"]
        rows["A"][idx] = a
        rows["R"][idx] = a - known_acceleration(ys, v, p, rho2)
        info[tr.group_id] = {"t0": t0, "drho": drho, "rho2": rho2, "v0": float(v[0]),
                             "y0": float(ys[0])}
    return rows, info


def simulate_closure(expr: Expr | None, p: dict, t: np.ndarray, *, y0: float, v0: float,
                     t0: float, rho2: float, drho: float) -> tuple[np.ndarray, np.ndarray, bool]:
    from scipy.integrate import solve_ivp

    def rhs(tt, s):
        y, v = s
        base = float(known_acceleration(np.array([y]), np.array([v]), p, rho2)[0])
        tau = tt - t0
        if expr is None or tau <= 0:
            return [v, base]
        with np.errstate(all="ignore"):
            f = float(evaluate(expr, {"tau": np.array([tau]), "V": np.array([v]),
                                      "dist": np.array([y - p["href"]]),
                                      "drho": np.array([drho])})[0])
        if not np.isfinite(f):
            f = 0.0
        return [v, base + f]

    sol = solve_ivp(rhs, (t[0], t[-1]), [y0, v0], t_eval=t, rtol=1e-7, atol=1e-9,
                    max_step=float(t[1] - t[0]) * 4)
    ok = sol.y.shape[1] == len(t)
    y = np.full(len(t), np.nan)
    v = np.full(len(t), np.nan)
    y[: sol.y.shape[1]], v[: sol.y.shape[1]] = sol.y
    return y, v, ok


def calibrate(expr: Expr, trajs: list[dict], p: dict, *, seed: int, n_starts: int = 3,
              span: float = 1.0, max_nfev: int = 40) -> dict:
    """Bounded multi-start least squares on simulated positions and velocities."""
    from scipy.optimize import least_squares

    consts = expr.constants()
    if not consts:
        return {"expression": expr, "status": "no_parameters", "spread": {}}
    x0 = np.array([c.value for c in consts], float)
    width = span * np.maximum(np.abs(x0), 1e-3) + 1e-6
    lo, hi = x0 - width, x0 + width
    sy = max(np.std(np.concatenate([d["y"] for d in trajs])), 1e-9)
    sv = max(np.std(np.concatenate([d["v"] for d in trajs])), 1e-9)

    def resid(theta):
        e = set_constants(expr, list(theta))
        out = []
        for d in trajs:
            y, v, ok = simulate_closure(e, p, d["t"], y0=d["y"][0], v0=d["v"][0], t0=d["t0"],
                                        rho2=d["rho2"], drho=d["drho"])
            r = np.concatenate([(y - d["y"]) / sy, (v - d["v"]) / sv])
            out.append(np.where(np.isfinite(r), r, 1e3))
        return np.concatenate(out)

    r0 = resid(x0)
    rng = np.random.default_rng(seed)
    starts = [x0] + [np.clip(x0 * (1 + rng.normal(0, 0.15, x0.shape)), lo, hi)
                     for _ in range(n_starts - 1)]
    sols = []
    for s0 in starts:
        try:
            sol = least_squares(resid, s0, bounds=(lo, hi), max_nfev=max_nfev)
            sols.append((float(np.mean(sol.fun ** 2)), sol.x))
        except Exception:
            continue
    sols.sort(key=lambda z: z[0])
    best_cost, best = sols[0]
    good = np.array([x for c, x in sols if c <= best_cost * 1.05 + 1e-15])
    spread = {f"c{i}": float(np.ptp(good[:, i])) for i in range(good.shape[1])}
    cost0 = float(np.mean(r0 ** 2))
    if best_cost >= cost0:
        best, best_cost = x0, cost0
    return {"expression": set_constants(expr, list(best)), "status": "calibrated",
            "initial_cost": cost0, "final_cost": best_cost, "spread": spread,
            "parameters": best.tolist(), "n_starts": len(starts)}


def run_closure(obs: ObservationSet, split: SplitPlan, *, known: dict,
                settings: SearchSettings | None = None, reference: Expr | None = None,
                reference_source: str = "none", eps_v: float = 0.05, window: int = 21,
                polyorder: int = 3, admissibility: dict | None = None,
                penalty_weights: dict | None = None, calibrate_models: bool = True,
                baseline: bool = True, max_train_calibration: int = 4,
                structure_rtol: float = 0.1) -> DiscoveryResult:
    t_start = time.perf_counter()
    settings = settings or SearchSettings()
    if split.unit != "group":
        raise ValueError("closure workflow needs a grouped (whole-trajectory) split")
    p = dict(known)
    rows, info = _prepare(obs, p, window, polyorder)
    post = rows["tau"] > 0
    masks = {k: split.mask(obs, k) for k in ("train", "validation", "test")}
    bind = lambda m: {f: rows[f][m] for f in FEATURES[:3]} | {"drho": obs.columns["drho"][m]}  # noqa: E731
    m_tr, m_va, m_te = (masks[k] & post for k in ("train", "validation", "test"))
    r_scale = float(np.std(rows["R"][m_tr])) or 1.0
    far = m_tr & (np.abs(rows["dist"]) > 5 * p["h"])
    hom = bind(m_tr)
    hom["drho"] = np.zeros_like(hom["drho"])
    objective = ClosureObjective(far_bindings=bind(far), hom_bindings=hom, r_scale=r_scale,
                                 weights={**ClosureObjective.__dataclass_fields__["weights"]
                                          .default_factory(), **(penalty_weights or {})},
                                 parsimony=float(settings.engine_options.get("parsimony", 2e-3)))
    problem = SearchProblem(train=bind(m_tr), y_train=rows["R"][m_tr], variables=FEATURES,
                            target="R", validation=bind(m_va), y_validation=rows["R"][m_va],
                            grammar=settings.grammar, model_form="residual_closure",
                            units=UNITS)
    engine = registry.create_engine(settings.engine, settings.engine_options)
    cs = engine.search(problem, settings.budget, seed=settings.seed, evaluator=objective)
    val_ctx = ScoringContext(problem.validation, problem.y_validation, "validation",
                             settings.grammar, problem)
    adm = {"max_P_hom": 0.05, "max_P_far": 0.2, "require_dim": True, **(admissibility or {})}
    admissible, rejected = [], []
    for c in cs.candidates:
        c.validation = objective.score(c.expression, val_ctx)
        t = c.train.terms
        ok = (c.validation.valid and t.get("P_hom", 1) <= adm["max_P_hom"]
              and t.get("P_far", 1) <= adm["max_P_far"]
              and (not adm["require_dim"] or t.get("P_dim", 1) == 0.0))
        (admissible if ok else rejected).append(c)
    pool = admissible or [c for c in cs.candidates if c.validation.valid]
    arch = ParetoArchive("nmse")
    for c in pool:
        arch.add(Candidate(c.expression, c.validation, c.complexity, raw=c.raw))
    front = arch.members()
    best_err = min(m.train.terms["nmse"] for m in front)
    chosen_expr = min((m for m in front if m.train.terms["nmse"] <= best_err * 1.1 + 1e-6),
                      key=lambda m: (m.complexity, m.train.terms["nmse"])).expression
    sel_idx = next(i for i, c in enumerate(cs.candidates) if c.expression.key() == chosen_expr.key())
    details: dict = {"known_model": "g'(y) - k(y) V with tanh density profile",
                     "activation": "H(tau) imposed", "admissibility": adm,
                     "n_admissible": len(admissible), "n_rejected": len(rejected),
                     "pareto_front": [{"equation": str(m.expression), "complexity": m.complexity,
                                       "validation_nmse": m.train.terms["nmse"]} for m in front],
                     "penalties_selected": {k: v for k, v in cs.candidates[sel_idx].train.terms.items()
                                            if k.startswith("P_")},
                     "bounce_check": "evaluated on calibrated rollouts (event classes)"}

    def traj_data(group_ids):
        out = []
        for tr in obs.trajectories(["y"]):
            if tr.group_id in group_ids:
                inf = info[tr.group_id]
                ys, v = smooth_and_differentiate(tr.t, tr.states["y"], window=window,
                                                 polyorder=polyorder)
                out.append({"id": tr.group_id, "t": tr.t, "y": ys, "v": v, "y_raw": tr.states["y"],
                            **inf})
        return out

    train_trajs = traj_data(set(split.ids("train")))[:max_train_calibration]
    test_trajs = traj_data(set(split.ids("test")))
    models = {"discovered": chosen_expr}
    if baseline:
        models["abaid_baseline"] = parse("-(1.0 * drho) * pexp(-(tau / 0.5))")
    calib = {}
    for name, e in list(models.items()):
        if name == "abaid_baseline":  # initialise the baseline amplitude from the residuals
            from ..search.objectives import refine_constants

            e = refine_constants(e, bind(m_tr), rows["R"][m_tr])
        if calibrate_models:
            c = calibrate(e, train_trajs, p, seed=derive_seed(settings.seed, "calib", name))
            models[name] = c.pop("expression")
            calib[name] = c
        else:
            models[name] = e
    details["calibration"] = {"protocol": "same bounded multi-start least squares on train "
                              "trajectories (positions + velocities)", **calib}
    metrics: list[MetricRecord] = []
    target = "closure"
    for part, m in (("train", m_tr), ("validation", m_va), ("test", m_te)):
        if m.any():
            metrics += prediction_metrics(evaluate(models["discovered"], bind(m)), rows["R"][m],
                                          split=part, target=target, scope="residual_label",
                                          reference_source="smoothed_acceleration_minus_known")
    per = {}
    for name, e in models.items():
        recs = []
        for d in test_trajs:
            y, v, ok = simulate_closure(e, p, d["t"], y0=d["y"][0], v0=d["v"][0], t0=d["t0"],
                                        rho2=d["rho2"], drho=d["drho"])
            obs_ev = process_trajectory(d["t"], d["y_raw"], href=p["href"], h=p["h"], eps_v=eps_v)
            sim_ev = process_trajectory(d["t"], y, href=p["href"], h=p["h"], eps_v=eps_v) if ok \
                else None
            recs.append({
                "trajectory_id": d["id"], "ok": ok,
                "position_rmse": float(np.sqrt(np.nanmean((y - d["y"]) ** 2))) if ok else None,
                "velocity_nmse": float(np.nanmean((v - d["v"]) ** 2) / max(np.var(d["v"]), 1e-12))
                if ok else None,
                "observed_class": obs_ev.event_class,
                "simulated_class": sim_ev.event_class if sim_ev else None,
                "observed_retention": obs_ev.retention_time,
                "simulated_retention": sim_ev.retention_time if sim_ev else None})
        per[name] = recs
        good = [r for r in recs if r["ok"]]
        tgt = target if name == "discovered" else f"{target}:{name}"
        agree = np.mean([r["observed_class"] == r["simulated_class"] for r in good]) if good else None
        rt = [abs(r["observed_retention"] - r["simulated_retention"]) for r in good
              if r["observed_retention"] is not None and r["simulated_retention"] is not None]
        metrics += [
            MetricRecord("rollout_position_rmse", float(np.mean([r["position_rmse"] for r in good]))
                         if good else None, "rollout", "test", tgt, units="m",
                         grouping_unit="trajectory", n=len(good)),
            MetricRecord("rollout_velocity_nmse", float(np.mean([r["velocity_nmse"] for r in good]))
                         if good else None, "rollout", "test", tgt, grouping_unit="trajectory",
                         n=len(good)),
            MetricRecord("event_class_agreement", float(agree) if agree is not None else None,
                         "events", "test", tgt, grouping_unit="trajectory", n=len(good)),
            MetricRecord("retention_time_abs_error", float(np.mean(rt)) if rt else None, "events",
                         "test", tgt, units="s", grouping_unit="trajectory", n=len(rt),
                         unavailable_reason=None if rt else "no paired retention times"),
            MetricRecord("rollout_failures", float(len(recs) - len(good)), "rollout", "test", tgt,
                         grouping_unit="trajectory", n=len(recs))]
    details["rollouts"] = per
    if m_te.any():
        recs, det = structure_metrics(models["discovered"], reference, bind(m_te), target=target,
                                      split="test", reference_source=reference_source,
                                      rtol=structure_rtol)
        metrics += recs
        details["structure"] = det
    eqm = EquationModel(models["discovered"], "closure_force", FEATURES,
                        model_form="residual_closure",
                        units={**{k: UNITS[k] for k in FEATURES}, "closure_force": "m/s^2"},
                        metadata={"activation": "H(tau)", "known_part": details["known_model"],
                                  "baseline": str(models.get("abaid_baseline")),
                                  "engine": cs.engine, "coupling_mode": cs.coupling_mode})
    runtime = time.perf_counter() - t_start
    metrics += _cost_metrics(eqm.complexity(), runtime, cs.budget_used.get("evaluations"), target)
    return DiscoveryResult(
        kind="closure", model=eqm, candidate_sets={target: cs}, selected={target: sel_idx},
        split=split, metrics=metrics, settings=settings, details=details,
        data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs)},
        runtime_seconds=runtime)
