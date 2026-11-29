"""SR with tabular, dual (tabular + graph) or graph-only scoring.

Three data modes share one workflow:

* ``pde`` - 1-D fields ``u(t, x)``; candidates are PDE right-hand sides
  ``u_t = f(u, u_x, u_xx, x, extra...)`` and graphs are spatio-temporal;
* ``trajectory`` - one state ``s`` with ``ds/dt = f(s, z)`` (ODE, delay with a
  teacher-forced lag, integral laws in derivative form); temporal-chain graphs;
* ``tabular`` - ``y = f(X)``; k-nearest-neighbour graphs over the inputs.

The GCN encoder is trained only on the training partition's graph and then frozen.
In ``dual`` and ``graph_only`` arms the graph objective is applied inside the
search (``in_search``); selection uses the same objective built on the
validation partition; evaluation uses held-out test units. Physical-consistency
checks and latent-geometry diagnostics are reported on test.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np

from .._seeding import derive_seed
from ..data.fields import fields_1d
from ..data.schema import ObservationSet, VariableSpec
from ..data.split import SplitPlan
from ..dynamics.discrete import PDE1DSimulator, spatial_derivatives
from ..evaluation.prediction import MetricRecord, prediction_metrics
from ..evaluation.structure import structure_metrics
from ..expressions.ast import Expr
from ..expressions.models import EquationModel, EquationSystem
from ..graphs.builders import SpatiotemporalGraphBuilder
from ..graphs.encoder import GraphAutoencoder
from ..graphs.general import (
    GeneralDualObjective,
    chain_graph,
    knn_graph,
    latent_geometry,
    series_batch,
    simulate_batch,
    symmetry_violation,
)
from ..graphs.objectives import (
    DualRepresentationObjective,
    boundary_mask,
    node_features,
    time_derivative,
)
from ..plugins import registry
from ..search.objectives import ErrorComplexityObjective
from ..search.protocol import ScoringContext, SearchProblem
from .direct import DiscoveryResult, SearchSettings, _cost_metrics, select_candidate

REPRESENTATIONS = ("tabular", "dual", "graph_only")
MODES = ("pde", "trajectory", "tabular")
DEFAULT_WEIGHTS = {
    "tabular": {"raw": 0.0, "derivative": 1.0, "node": 0.0, "mmd": 0.0},
    "dual": {"raw": 1.0, "derivative": 1.0, "node": 1.0, "mmd": 1.0},
    "graph_only": {"raw": 0.0, "derivative": 0.0, "node": 1.0, "mmd": 1.0},
}


def add_pde_columns(obs: ObservationSet, dx: float, bc: str) -> ObservationSet:
    cols = {k: np.full(len(obs), np.nan) for k in ("u_x", "u_xx", "u_t")}
    index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
    for rf in fields_1d(obs, ["u"]):
        U = rf.values["u"]
        ux, uxx = spatial_derivatives(U, dx, bc)
        ut = time_derivative(U, rf.t)
        rows = np.array([index[s] for s in rf.sample_ids.ravel()])
        cols["u_x"][rows], cols["u_xx"][rows], cols["u_t"][rows] = ux.ravel(), uxx.ravel(), ut.ravel()
    out = obs
    for k, v in cols.items():
        role = "target" if k == "u_t" else "input"
        out = out.with_column(VariableSpec(k, role), v, origin="derived",
                              transform=f"stencil:central2:{bc}" if k != "u_t"
                              else "time_derivative/central2", source=["u"])
    return out


def run_graph(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    dx: float,
    bc: str,
    representation: str = "dual",
    weights: Mapping[str, float] | None = None,
    encoder_options: Mapping | None = None,
    settings: SearchSettings | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.05,
    mode: str = "pde",
    target: str = "u",
    features: list[str] | None = None,
    symmetries: list[dict] | None = None,
    ic_window: float = 0.1,
    geometry: bool = True,
) -> DiscoveryResult:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {REPRESENTATIONS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode != "pde":
        if not features:   # default: every input (trajectory mode: the other states first)
            others = [v.id for v in obs.variables if v.role == "state" and v.id != target]
            features = [*(others if mode == "trajectory" else []), *obs.ids_with_role("input")]
        return _run_general(obs, split, mode=mode, target=target, features=list(features or []),
                            representation=representation, weights=weights,
                            encoder_options=encoder_options, settings=settings,
                            reference=reference, reference_source=reference_source,
                            structure_rtol=structure_rtol, symmetries=symmetries or [],
                            ic_window=ic_window, geometry=geometry)
    if split.unit != "group":
        raise ValueError("graph workflow needs a grouped (whole-run) split")
    t0 = time.perf_counter()
    settings = settings or SearchSettings()
    w = {**DEFAULT_WEIGHTS[representation], **(weights or {})}
    data = add_pde_columns(obs, dx, bc)
    extra = list(features or [])
    inputs = ["u", "u_x", "u_xx", *extra]
    masks = {p: split.mask(data, p) for p in ("train", "validation", "test")}
    runs = {p: fields_1d(data, ["u", *extra], rows=m) if m.any() else []
            for p, m in masks.items()}
    builder = SpatiotemporalGraphBuilder("x")
    graphs = {p: builder.build(data, masks[p]) if masks[p].any() else None for p in masks}
    details: dict = {"representation": representation, "weights": w, "bc": bc, "dx": dx,
                     "graph_nodes": {p: (len(g.node_ids) if g else 0) for p, g in graphs.items()},
                     "graph_edges": {p: (int(g.adjacency.nnz // 2) if g else 0)
                                     for p, g in graphs.items()}}
    encoder = None
    if w.get("node", 0) > 0 or w.get("mmd", 0) > 0 or geometry:
        X = np.vstack([node_features(r.values["u"], dx, bc) for r in runs["train"]])
        encoder = GraphAutoencoder(seed=derive_seed(settings.seed, "encoder") % (2**31),
                                   **dict(encoder_options or {})).fit(graphs["train"], X)
        details["encoder"] = {**encoder.to_dict(), "trained_on": "train", "frozen": True}
    m_tr, m_va, m_te = masks["train"], masks["validation"], masks["test"]
    y = data.columns["u_t"]
    problem = SearchProblem(
        train=data.bindings(inputs, m_tr), y_train=y[m_tr], variables=tuple(inputs), target="u_t",
        validation=data.bindings(inputs, m_va), y_validation=y[m_va], grammar=settings.grammar,
        model_form="pde_rhs")
    parsimony = float(settings.engine_options.get("parsimony", 1e-3))
    if representation == "tabular":
        train_obj, val_obj = None, ErrorComplexityObjective(parsimony)
        val_ctx = ScoringContext(problem.validation, problem.y_validation, "validation",
                                 settings.grammar, problem)
    else:
        kw = {"extra": tuple(extra), "symmetries": list(symmetries or []),
              "ic_window": ic_window}
        enc = encoder if (w.get("node", 0) > 0 or w.get("mmd", 0) > 0) else None
        train_obj = DualRepresentationObjective(runs["train"], graphs["train"], enc, dx, bc,
                                                w, parsimony, **kw)
        val_obj = DualRepresentationObjective(runs["validation"], graphs["validation"], enc,
                                              dx, bc, w, parsimony, **kw)
        val_ctx = ScoringContext(problem.validation, problem.y_validation, "validation",
                                 settings.grammar, problem)
    if settings.engine == "pinn_sr":
        cs = _pinn_pde(problem, runs["train"], extra, settings, details)
    else:
        engine = registry.create_engine(settings.engine, settings.engine_options)
        train_obj = _coupled(engine, train_obj, details)
        cs = engine.search(problem, settings.budget, seed=settings.seed, evaluator=train_obj)
    idx = select_candidate(cs, val_ctx, val_obj, settings.selection)
    chosen = cs.candidates[idx]
    allv = ["u", "u_x", "u_xx", "x", *extra]
    eq = EquationModel(chosen.expression, "u", tuple(allv), model_form="pde_rhs",
                       metadata={"engine": cs.engine, "coupling_mode": cs.coupling_mode,
                                 "representation": representation})
    system = EquationSystem(("u",), {"u": eq}, model_form="pde_rhs",
                            exogenous=("u_x", "u_xx", "x", *extra),
                            metadata={"bc": bc, "dx": dx, "stencil": "central2"})
    details["simulator_calls"] = {"train_objective": getattr(train_obj, "simulator_calls", 0),
                                  "validation_objective": getattr(val_obj, "simulator_calls", 0)}
    metrics: list[MetricRecord] = []
    for part, m in (("train", m_tr), ("validation", m_va), ("test", m_te)):
        if m.any():
            metrics += prediction_metrics(eq.evaluate(data.bindings(allv, m)),
                                          y[m], split=part, target="u_t", scope="derivative_label",
                                          reference_source="finite_difference:central2")
    per, bc_res = [], []
    for r in runs["test"]:
        res = PDE1DSimulator(dx=dx, bc=bc, grid=r.grid).rollout(
            system, r.values["u"][0], r.t, {e: r.values[e] for e in extra} or None)
        rec = {"trajectory_id": r.run, "status": res.status, "reason": res.reason}
        if res.ok:
            U = r.values["u"]
            rec["nmse"] = float(np.mean((res.y - U) ** 2) / max(np.var(U), 1e-12))
            bm = boundary_mask(U.shape, ic_window)
            bc_res.append(float(np.mean((res.y[bm] - U[bm]) ** 2) / max(np.var(U), 1e-12)))
        per.append(rec)
    ok = [p["nmse"] for p in per if "nmse" in p]
    metrics += [MetricRecord("rollout_nmse", float(np.mean(ok)) if ok else None, "rollout", "test",
                             "u", grouping_unit="trajectory", n=len(ok),
                             unavailable_reason=None if ok else "no successful rollouts"),
                MetricRecord("rollout_failures", float(len(per) - len(ok)), "rollout", "test", "u",
                             grouping_unit="trajectory", n=len(per))]
    details["rollout"] = {"test": per}
    if m_te.any():
        metrics += physical_consistency(eq.expression, data.bindings(allv, m_te),
                                        symmetries or [], bc_res, "u")
        if geometry and encoder is not None and graphs["test"] is not None:
            Xt = np.vstack([node_features(r.values["u"], dx, bc) for r in runs["test"]])
            labels = np.repeat([r.run for r in runs["test"]],
                               [r.values["u"].size for r in runs["test"]])
            metrics += _geometry_metrics(graphs["test"], Xt, encoder, labels, "u", details)
        recs, det = structure_metrics(eq.expression, reference,
                                      data.bindings(allv, m_te), target="u",
                                      split="test", reference_source=reference_source,
                                      rtol=structure_rtol)
        metrics += recs
        details["structure"] = {"u": det}
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(system.complexity(), runtime, cs.budget_used.get("evaluations"), "u")
    metrics.append(MetricRecord("simulator_calls", float(details["simulator_calls"]["train_objective"]),
                                "cost", "all", "u", reference_source="measured"))
    return DiscoveryResult(
        kind="graph", model=system, candidate_sets={"u": cs}, selected={"u": idx}, split=split,
        metrics=metrics, settings=settings, details=details, data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs),
                 "variables": [v.to_dict() for v in data.variables],
                 "lineage": data.lineage.to_dict()}, runtime_seconds=runtime)


def physical_consistency(expr: Expr, bindings: dict, symmetries: list, bc_residuals: list,
                         target: str) -> list[MetricRecord]:
    """Physical-consistency checks on test: declared-symmetry violation and normalised
    BC/IC residual of the simulated solution (0 = consistent)."""
    sv = symmetry_violation(expr, bindings, symmetries) if symmetries else None
    return [
        MetricRecord("symmetry_violation", sv, "physical_consistency", "test", target,
                     reference_source="declared_symmetries",
                     unavailable_reason=None if sv is not None else "no symmetries declared"),
        MetricRecord("bc_ic_residual", float(np.mean(bc_residuals)) if bc_residuals else None,
                     "physical_consistency", "test", target, reference_source="observed",
                     n=len(bc_residuals),
                     unavailable_reason=None if bc_residuals else "no successful rollouts"),
    ]


def _geometry_metrics(graph, X, encoder, labels, target, details) -> list[MetricRecord]:
    geo = latent_geometry(graph, X, encoder, labels)
    details["latent_geometry"] = geo
    out = []
    for space in ("raw", "latent"):
        for k in ("compactness", "silhouette"):
            v = geo[space][k]
            out.append(MetricRecord(f"{k}_{space}", v, "latent_geometry", "test", target,
                                    reference_source="frozen_encoder",
                                    unavailable_reason=None if v is not None
                                    else "fewer than two label groups"))
    return out


def _run_general(obs, split, *, mode, target, features, representation, weights,
                 encoder_options, settings, reference, reference_source, structure_rtol,
                 symmetries, ic_window, geometry) -> DiscoveryResult:
    t0 = time.perf_counter()
    settings = settings or SearchSettings()
    w = {**DEFAULT_WEIGHTS[representation], **(weights or {})}
    if mode == "tabular":
        w = {**w, "derivative": 0.0} if representation != "tabular" else w
    if mode == "trajectory" and split.unit != "group":
        raise ValueError("trajectory graph workflow needs a grouped (whole-run) split")
    split.check_covers(obs)
    masks = {p: split.mask(obs, p) for p in ("train", "validation", "test")}
    parsimony = float(settings.engine_options.get("parsimony", 1e-3))
    details: dict = {"representation": representation, "weights": w, "mode": mode,
                     "features": features, "symmetries": symmetries}

    if mode == "tabular":
        inputs = list(features)
        y_all = obs.columns[target]

        def part(p):
            m = masks[p]
            b = obs.bindings(inputs, m)
            g = knn_graph(np.column_stack([b[f] for f in inputs]), obs.sample_ids[m])
            return b, y_all[m], g

        parts = {p: part(p) for p in masks if masks[p].any()}
        node_x = {p: np.column_stack([v[0][f] for f in inputs] + [v[1]]) for p, v in parts.items()}
        graphs = {p: v[2] for p, v in parts.items()}
        y_problem = y_all
        label_target = target
        scope = "observed_label"
    else:
        inputs = [target, *features]
        batches = {p: series_batch(obs, target, features, masks[p]) for p in masks
                   if masks[p].any()}
        graphs = {p: chain_graph(np.repeat(np.arange(len(b.runs)), len(b.t)),
                                 [f"{r}:{k}" for r in b.runs for k in range(len(b.t))])
                  for p, b in batches.items()}
        node_x = {p: np.column_stack([b.S.ravel(), b.dS.ravel()]
                                     + [b.Z[f].ravel() for f in features])
                  for p, b in batches.items()}
        # derivative labels aligned with obs rows
        y_problem = np.full(len(obs), np.nan)
        tcol = obs.columns[obs.time]
        for p, b in batches.items():
            for i, r in enumerate(b.runs):
                rows = np.flatnonzero(masks[p] & (obs.group_ids == r))
                rows = rows[np.argsort(tcol[rows])]
                y_problem[rows] = b.dS[i]
        label_target = f"d{target}/dt"
        scope = "derivative_label"
    details["graph_nodes"] = {p: len(g.node_ids) for p, g in graphs.items()}
    details["graph_edges"] = {p: int(g.adjacency.nnz // 2) for p, g in graphs.items()}
    encoder = None
    if w.get("node", 0) > 0 or w.get("mmd", 0) > 0 or geometry:
        encoder = GraphAutoencoder(seed=derive_seed(settings.seed, "encoder") % (2**31),
                                   **dict(encoder_options or {})).fit(graphs["train"],
                                                                      node_x["train"])
        details["encoder"] = {**encoder.to_dict(), "trained_on": "train", "frozen": True}
    m_tr, m_va, m_te = masks["train"], masks["validation"], masks["test"]
    problem = SearchProblem(
        train=obs.bindings(inputs, m_tr), y_train=y_problem[m_tr], variables=tuple(inputs),
        target=label_target, validation=obs.bindings(inputs, m_va),
        y_validation=y_problem[m_va], grammar=settings.grammar,
        model_form="explicit_map" if mode == "tabular" else "ode_rhs")
    val_ctx = ScoringContext(problem.validation, problem.y_validation, "validation",
                             settings.grammar, problem)

    def make_obj(p):
        enc = encoder if (w.get("node", 0) > 0 or w.get("mmd", 0) > 0) else None
        if mode == "tabular":
            b, yv, g = parts[p]
            return GeneralDualObjective("tabular", g, enc, features, target, w, bindings=b,
                                        y=yv, symmetries=symmetries, parsimony=parsimony)
        return GeneralDualObjective("trajectory", graphs[p], enc, features, target, w,
                                    batch=batches[p], symmetries=symmetries,
                                    ic_window=ic_window, parsimony=parsimony)

    if representation == "tabular":
        train_obj, val_obj = None, ErrorComplexityObjective(parsimony)
    else:
        train_obj, val_obj = make_obj("train"), make_obj("validation")
    if settings.engine == "pinn_sr":
        if mode != "trajectory":
            raise ValueError("pinn_sr needs coordinates: graph modes 'pde' or 'trajectory'")
        cs = _pinn_trajectory(problem, batches["train"], target, features, settings, details)
    else:
        engine = registry.create_engine(settings.engine, settings.engine_options)
        train_obj = _coupled(engine, train_obj, details)
        cs = engine.search(problem, settings.budget, seed=settings.seed, evaluator=train_obj)
    idx = select_candidate(cs, val_ctx, val_obj, settings.selection)
    chosen = cs.candidates[idx]
    form = "explicit_map" if mode == "tabular" else "ode_rhs"
    eq = EquationModel(chosen.expression, target, tuple(inputs), model_form=form,
                       metadata={"engine": cs.engine, "coupling_mode": cs.coupling_mode,
                                 "representation": representation, "graph_mode": mode})
    details["simulator_calls"] = {"train_objective": getattr(train_obj, "simulator_calls", 0),
                                  "validation_objective": getattr(val_obj, "simulator_calls", 0)}
    metrics: list[MetricRecord] = []
    for part_name, m in (("train", m_tr), ("validation", m_va), ("test", m_te)):
        if m.any():
            metrics += prediction_metrics(eq.evaluate(obs.bindings(list(inputs), m)),
                                          y_problem[m], split=part_name, target=target,
                                          scope=scope, reference_source="observed"
                                          if mode == "tabular" else "finite_difference:central2")
    bc_res: list = []
    if mode == "trajectory" and m_te.any():
        b = batches["test"]
        Sh, ok = simulate_batch(eq.expression, b, target)
        per = []
        for i, r in enumerate(b.runs):
            rec = {"trajectory_id": r, "status": "ok" if ok else "diverged"}
            if ok:
                rec["nmse"] = float(np.mean((Sh[i] - b.S[i]) ** 2) / max(np.var(b.S[i]), 1e-12))
                wn = max(2, int(round(ic_window * len(b.t))))
                bc_res.append(float(np.mean((Sh[i, :wn] - b.S[i, :wn]) ** 2)
                                    / max(np.var(b.S[i]), 1e-12)))
            per.append(rec)
        okv = [p["nmse"] for p in per if "nmse" in p]
        metrics += [MetricRecord("rollout_nmse", float(np.mean(okv)) if okv else None, "rollout",
                                 "test", target, grouping_unit="trajectory", n=len(okv),
                                 unavailable_reason=None if okv else "no successful rollouts"),
                    MetricRecord("rollout_failures", float(len(per) - len(okv)), "rollout",
                                 "test", target, grouping_unit="trajectory", n=len(per))]
        details["rollout"] = {"test": per}
    if m_te.any():
        tb = obs.bindings(list(inputs), m_te)
        metrics += physical_consistency(eq.expression, tb, symmetries, bc_res, target)
        if mode == "tabular":
            metrics = [r for r in metrics if r.metric != "bc_ic_residual"]
        if geometry and encoder is not None:
            if mode == "tabular":
                yv = parts["test"][1]
                labels = np.digitize(yv, np.quantile(yv, [0.2, 0.4, 0.6, 0.8]))
            else:
                labels = np.repeat(batches["test"].runs, len(batches["test"].t))
            metrics += _geometry_metrics(graphs["test"], node_x["test"], encoder, labels,
                                         target, details)
        recs, det = structure_metrics(eq.expression, reference, tb, target=target, split="test",
                                      reference_source=reference_source, rtol=structure_rtol)
        metrics += recs
        details["structure"] = {target: det}
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(eq.complexity(), runtime, cs.budget_used.get("evaluations"), target)
    metrics.append(MetricRecord("simulator_calls",
                                float(details["simulator_calls"]["train_objective"]),
                                "cost", "all", target, reference_source="measured"))
    if mode == "tabular":
        model = eq
    else:
        model = EquationSystem((target,), {target: eq}, model_form="ode_rhs",
                               exogenous=tuple(features), metadata={"teacher_forced": features})
    return DiscoveryResult(
        kind="graph", model=model, candidate_sets={target: cs}, selected={target: idx},
        split=split, metrics=metrics, settings=settings, details=details,
        data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs),
                 "variables": [v.to_dict() for v in obs.variables],
                 "lineage": obs.lineage.to_dict()}, runtime_seconds=runtime)


def _coupled(engine, train_obj, details: dict):
    """Engines that accept neither an in-search objective nor reranking (e.g. SINDy) fit
    natively; the dual objective is then applied at validation selection only, and the
    trial records ``graph_coupling: selection_only``."""
    if train_obj is None:
        details["graph_coupling"] = "none"
        return None
    caps = engine.capabilities()
    if caps.supports("in_search") or caps.supports("rerank"):
        details["graph_coupling"] = "in_search" if caps.supports("in_search") else "rerank"
        return train_obj
    details["graph_coupling"] = "selection_only"
    return None


def _pinn_config(settings):
    from ..search.native.pinn_sr import PINNSRConfig

    opts = dict(settings.engine_options)
    parsimony = float(opts.pop("parsimony", 1e-3))
    if "thresholds" in opts:
        opts["thresholds"] = tuple(opts["thresholds"])
    return PINNSRConfig(**opts), parsimony


def _pinn_pde(problem, train_runs, extra, settings, details):
    """PINN-SR on the training fields (coordinates t, x; one-hot run input)."""
    from ..search.native.pinn_sr import candidate_set, pinn_sr

    cfg, parsimony = _pinn_config(settings)
    coords, runs_idx, u, exo = [], [], [], {e: [] for e in extra}
    for k, r in enumerate(train_runs):
        T, X = np.meshgrid(r.t, r.grid, indexing="ij")
        coords.append(np.column_stack([T.ravel(), X.ravel()]))
        runs_idx.append(np.full(T.size, k))
        u.append(r.values["u"].ravel())
        for e in extra:
            exo[e].append(r.values[e].ravel())
    fit = pinn_sr(np.vstack(coords), np.concatenate(runs_idx), len(train_runs),
                  np.concatenate(u), {e: np.concatenate(v) for e, v in exo.items()},
                  spatial=True, state="u", config=cfg, seed=settings.seed)
    details["pinn_sr"] = {"history": fit["history"], "n_collocation": fit["n_points"],
                                "library_size": len(fit["terms"])}
    return candidate_set(problem, fit, parsimony=parsimony, budget=settings.budget)


def _pinn_trajectory(problem, batch, target, features, settings, details):
    """PINN-SR on the training trajectories (coordinate t; one-hot run input; other
    columns teacher-forced at the observation times)."""
    from ..search.native.pinn_sr import candidate_set, pinn_sr

    cfg, parsimony = _pinn_config(settings)
    nr, nt = batch.S.shape
    coords = np.tile(batch.t, nr)[:, None]
    run_idx = np.repeat(np.arange(nr), nt)
    fit = pinn_sr(coords, run_idx, nr, batch.S.ravel(),
                  {f: batch.Z[f].ravel() for f in features}, spatial=False, state=target,
                  config=cfg, seed=settings.seed)
    details["pinn_sr"] = {"history": fit["history"], "n_collocation": fit["n_points"],
                                "library_size": len(fit["terms"])}
    return candidate_set(problem, fit, parsimony=parsimony, budget=settings.budget)
