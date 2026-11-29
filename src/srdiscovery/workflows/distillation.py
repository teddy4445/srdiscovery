"""Output distillation (GBM → SR) and activation distillation (MLP → symbolic layer).

Both workflows train the teacher on the **training rows only**, run SR on the
original input features, and score students separately against observed
labels (scope ``observed_label``) and against teacher predictions (scope
``teacher_fidelity``). A direct-SR control on the same rows, split and
search budget is produced in the same call so the comparison is paired.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .._seeding import derive_seed
from ..data.schema import ObservationSet, VariableSpec
from ..data.split import SplitPlan
from ..distillation.models import LinearHead, SymbolicLayerModel
from ..distillation.teachers import cross_fit_predictions, make_teacher
from ..evaluation.prediction import MetricRecord, prediction_metrics
from ..expressions.ast import Const, Expr
from ..expressions.models import EquationModel
from .direct import DiscoveryResult, SearchSettings, _cost_metrics, run_direct

TARGET_MODES = ("in_sample", "cross_fit")


def _X(obs: ObservationSet, inputs: Sequence[str], mask: np.ndarray) -> np.ndarray:
    return np.column_stack([obs.columns[c][mask] for c in inputs])


def _teacher_metrics(pred_student, pred_teacher, *, split: str, target: str) -> list[MetricRecord]:
    return [replace(m, metric="teacher_fidelity_" + m.metric if m.metric == "nmse" else m.metric)
            for m in prediction_metrics(pred_student, pred_teacher, split=split, target=target,
                                        scope="teacher_fidelity", reference_source="teacher")]


@dataclass
class OutputDistillationConfig:
    teacher: str = "knn"
    teacher_options: dict = field(default_factory=dict)
    target_mode: str = "in_sample"
    cross_fit_folds: int = 5
    run_direct_control: bool = True
    response_surface: bool = False
    response_surface_grid: int = 15

    @classmethod
    def from_dict(cls, d: dict | None) -> OutputDistillationConfig:
        return cls(**(d or {}))


def response_surface(models: dict, obs: ObservationSet, inputs: list[str], train: np.ndarray, *,
                     n: int = 15) -> dict:
    """Two-feature response surfaces: the two inputs
    with the largest teacher permutation importance on the training rows span an ``n x n``
    grid (5th-95th percentiles); other inputs are held at their training medians. Returns
    the grid, each model's surface and its NRMSE against the teacher surface."""
    rng = np.random.default_rng(0)
    base = {c: obs.columns[c][train] for c in inputs}
    ref = np.asarray(models["teacher"](base), float)
    imp = {}
    for c in inputs:
        b = dict(base)
        b[c] = rng.permutation(b[c])
        imp[c] = float(np.mean((np.asarray(models["teacher"](b), float) - ref) ** 2))
    a, b2 = sorted(inputs, key=lambda c: (-imp[c], c))[:2]
    ga = np.quantile(base[a], np.linspace(0.05, 0.95, n))
    gb = np.quantile(base[b2], np.linspace(0.05, 0.95, n))
    A, B = np.meshgrid(ga, gb, indexing="ij")
    grid = {c: np.full(A.size, float(np.median(base[c]))) for c in inputs}
    grid[a], grid[b2] = A.ravel(), B.ravel()
    surf = {}
    for name, f in models.items():
        with np.errstate(all="ignore"):
            surf[name] = (np.asarray(f(grid), float) * np.ones(A.size)).reshape(n, n)
    t = surf["teacher"]
    scale = float(np.std(t)) or 1.0
    nrmse = {k: float(np.sqrt(np.nanmean((v - t) ** 2)) / scale) for k, v in surf.items()
             if k != "teacher"}
    return {"features": [a, b2], "importance": imp, "grid": {a: ga.tolist(), b2: gb.tolist()},
            "surfaces": {k: v.tolist() for k, v in surf.items()}, "nrmse_vs_teacher": nrmse}


def run_output_distillation(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    target: str,
    inputs: Sequence[str] | None = None,
    config: OutputDistillationConfig | None = None,
    settings: SearchSettings | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
) -> DiscoveryResult:
    t0 = time.perf_counter()
    cfg = config or OutputDistillationConfig()
    if cfg.target_mode not in TARGET_MODES:
        raise ValueError(f"target_mode must be one of {TARGET_MODES}")
    settings = settings or SearchSettings()
    inputs = list(inputs) if inputs is not None else obs.ids_with_role("input")
    m_tr = split.mask(obs, "train")
    from ..cache import content_key, fitted

    Xtr, ytr = _X(obs, inputs, m_tr), obs.columns[target][m_tr]
    teacher = fitted(content_key(f"teacher:{cfg.teacher}", cfg.teacher_options, Xtr, ytr),
                     lambda: make_teacher(cfg.teacher, **dict(cfg.teacher_options)).fit(Xtr, ytr))
    allX = _X(obs, inputs, np.ones(len(obs), bool))
    teacher_all = teacher.predict(allX)
    tname = f"{target}__teacher"
    student_target = teacher_all.copy()
    if cfg.target_mode == "cross_fit":
        student_target[m_tr] = cross_fit_predictions(
            cfg.teacher, cfg.teacher_options, allX[m_tr], obs.columns[target][m_tr],
            folds=cfg.cross_fit_folds, seed=derive_seed(settings.seed, "crossfit"))
    # Student targets: teacher outputs on train (and validation for selection).
    # Test rows keep the observed label so no teacher value is scored as truth.
    m_te = split.mask(obs, "test")
    student_target[m_te] = obs.columns[target][m_te]
    data = obs.with_column(VariableSpec(tname, "target", f"teacher prediction of {target}",
                                        obs.var(target).units), student_target, origin="derived",
                           transform=f"teacher:{cfg.teacher}:{cfg.target_mode}", source=inputs)
    student = run_direct(data, split, target=tname, inputs=inputs, settings=settings,
                         reference=reference, reference_source=reference_source)
    model = replace(student.model, target=target, metadata={
        **student.model.metadata, "distilled_from": teacher.describe(),
        "student_target": cfg.target_mode})
    metrics: list[MetricRecord] = []
    for part in ("train", "validation", "test"):
        m = split.mask(obs, part)
        if not m.any():
            continue
        pred = model.evaluate({c: obs.columns[c][m] for c in inputs})
        metrics += prediction_metrics(pred, obs.columns[target][m], split=part, target=target)
        metrics += _teacher_metrics(pred, teacher_all[m], split=part, target=target)
        metrics += prediction_metrics(teacher_all[m], obs.columns[target][m], split=part,
                                      target=f"{target}:teacher", reference_source="observed")
    metrics += [m for m in student.metrics if m.scope in ("structure", "structure_cost")]
    ytr = obs.columns[target][m_tr]
    identical = float(np.mean(np.abs(student_target[m_tr] - ytr) <= 1e-12 * (1 + np.abs(ytr))))
    details = {"teacher": teacher.describe(), "target_mode": cfg.target_mode,
               "train_targets_identical_to_labels": identical,
               "degenerate_teacher_targets": identical > 0.99,
               "student_target_rows": {"train": "teacher" if cfg.target_mode == "in_sample"
                                       else "teacher_cross_fit", "validation": "teacher",
                                       "test": "observed (evaluation only)"},
               "student_structure": student.details.get("structure")}
    candidate_sets = {target: student.candidate_sets[tname]}
    selected = {target: student.selected[tname]}
    if cfg.run_direct_control:
        direct = run_direct(obs, split, target=target, inputs=inputs, settings=settings,
                            reference=reference, reference_source=reference_source)
        for m in direct.metrics:
            if m.scope in ("observed_label", "structure", "structure_cost"):
                metrics.append(replace(m, target=f"{target}:direct_sr"))
        te = split.mask(obs, "test")
        if te.any():
            dpred = direct.model.evaluate({c: obs.columns[c][te] for c in inputs})
            metrics += [replace(m, target=f"{target}:direct_sr")
                        for m in _teacher_metrics(dpred, teacher_all[te], split="test",
                                                  target=target)]
        details["direct_control"] = {"equation": str(direct.model),
                                     "same_rows_and_budget": True,
                                     "budget": settings.budget.to_dict()}
        candidate_sets[f"{target}:direct_sr"] = direct.candidate_sets[target]
        selected[f"{target}:direct_sr"] = direct.selected[target]
    if cfg.response_surface and len(inputs) >= 2:
        fns = {"teacher": lambda b: teacher.predict(np.column_stack([b[c] for c in inputs])),
               "student": lambda b: model.evaluate(b)}
        if cfg.run_direct_control:
            fns["direct_sr"] = lambda b: direct.model.evaluate(b)
        rs = response_surface(fns, obs, inputs, m_tr, n=cfg.response_surface_grid)
        details["response_surface"] = rs
        for name in [k for k in rs["surfaces"] if k != "teacher"]:
            metrics.append(MetricRecord(
                "response_surface_nrmse", rs["nrmse_vs_teacher"][name], "teacher_fidelity",
                "grid", target if name == "student" else f"{target}:{name}",
                direction="minimize", reference_source="teacher_response_surface",
                n=cfg.response_surface_grid ** 2))
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(model.complexity(), runtime, None, target)
    return DiscoveryResult(
        kind="output_distillation", model=model, candidate_sets=candidate_sets, selected=selected,
        split=split, metrics=metrics, settings=settings, details=details,
        data_fingerprint=obs.fingerprint(), dataset=student.dataset, runtime_seconds=runtime)


@dataclass
class ActivationDistillationConfig:
    teacher_options: dict = field(default_factory=lambda: {"hidden": (8, 8), "epochs": 150,
                                                           "lr": 0.01})
    layer: int = -1
    head_fit: str = "least_squares"  # or "sgd"
    head_options: dict = field(default_factory=lambda: {"lr": 0.01, "epochs": 100})
    run_direct_control: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> ActivationDistillationConfig:
        return cls(**(d or {}))


def run_activation_distillation(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    target: str,
    inputs: Sequence[str] | None = None,
    config: ActivationDistillationConfig | None = None,
    settings: SearchSettings | None = None,
) -> DiscoveryResult:
    t0 = time.perf_counter()
    cfg = config or ActivationDistillationConfig()
    settings = settings or SearchSettings()
    inputs = list(inputs) if inputs is not None else obs.ids_with_role("input")
    m_tr = split.mask(obs, "train")
    topts = {**cfg.teacher_options, "seed": cfg.teacher_options.get(
        "seed", derive_seed(settings.seed, "teacher") % (2**31))}
    from ..cache import content_key, fitted

    Xtr, ytr = _X(obs, inputs, m_tr), obs.columns[target][m_tr]
    teacher = fitted(content_key("teacher:mlp", topts, Xtr, ytr),
                     lambda: make_teacher("mlp", **dict(topts)).fit(Xtr, ytr))
    allX = _X(obs, inputs, np.ones(len(obs), bool))
    acts = teacher.hidden_activations(allX, cfg.layer)
    n_neurons = acts.shape[1]
    equations: list[EquationModel] = []
    neuron_records, candidate_sets, selected = [], {}, {}
    for j in range(n_neurons):
        name = f"h{j}"
        a = acts[:, j]
        if np.ptp(a[m_tr]) < 1e-12:
            eq = EquationModel(Const(float(a[m_tr].mean()) if m_tr.any() else 0.0), name,
                               tuple(inputs), metadata={"status": "constant_neuron"})
            equations.append(eq)
            neuron_records.append({"neuron": j, "status": "constant_neuron",
                                   "equation": str(eq.expression)})
            continue
        data = obs.with_column(VariableSpec(name, "target", f"activation {j}"), a,
                               origin="derived", transform=f"mlp_activation:layer{cfg.layer}",
                               source=inputs)
        s = replace(settings, seed=derive_seed(settings.seed, "neuron", j))
        try:
            r = run_direct(data, split, target=name, inputs=inputs, settings=s)
        except Exception as exc:  # per-neuron failure stays visible
            eq = EquationModel(Const(float(a[m_tr].mean())), name, tuple(inputs),
                               metadata={"status": "failed", "reason": str(exc)})
            equations.append(eq)
            neuron_records.append({"neuron": j, "status": "failed", "reason": str(exc)})
            continue
        equations.append(replace(r.model, metadata={**r.model.metadata, "neuron": j}))
        candidate_sets[name], selected[name] = r.candidate_sets[name], r.selected[name]
        te = split.mask(obs, "test")
        fid = float(np.mean((r.model.evaluate({c: obs.columns[c][te] for c in inputs}) - a[te]) ** 2)
                    / max(np.var(a[te]), 1e-12)) if te.any() else None
        neuron_records.append({"neuron": j, "status": "ok", "equation": str(r.model.expression),
                               "complexity": r.model.complexity(), "test_activation_nmse": fid})
    layer = SymbolicLayerModel(equations=tuple(equations), target=target, variables=tuple(inputs),
                               head=LinearHead(np.zeros(n_neurons), 0.0))
    H_tr = layer.layer_outputs({c: obs.columns[c][m_tr] for c in inputs})
    frozen_before = layer.equations_fingerprint()
    head = LinearHead.fit(H_tr, obs.columns[target][m_tr], method=cfg.head_fit,
                          seed=derive_seed(settings.seed, "head"), **cfg.head_options)
    layer = replace(layer, head=head)
    assert layer.equations_fingerprint() == frozen_before  # symbolic layer frozen during head fit
    W, b = teacher.output_layer()
    metrics: list[MetricRecord] = []
    for part in ("train", "validation", "test"):
        m = split.mask(obs, part)
        if not m.any():
            continue
        X = {c: obs.columns[c][m] for c in inputs}
        pred = layer.evaluate(X)
        tpred = teacher.predict(allX[m])
        metrics += prediction_metrics(pred, obs.columns[target][m], split=part, target=target)
        metrics += _teacher_metrics(pred, tpred, split=part, target=target)
        metrics += prediction_metrics(tpred, obs.columns[target][m], split=part,
                                      target=f"{target}:teacher")
        H = layer.layer_outputs(X)
        metrics.append(MetricRecord("activation_fidelity_nmse",
                                    float(np.mean([np.mean((H[:, j] - acts[m, j]) ** 2)
                                                   / max(np.var(acts[m, j]), 1e-12)
                                                   for j in range(n_neurons)])),
                                    "teacher_fidelity", part, "activations",
                                    reference_source="teacher_activations"))
    details = {"teacher": teacher.describe(), "n_neurons": n_neurons, "neurons": neuron_records,
               "head": head.to_dict(), "teacher_output_layer": {"W": W.tolist(), "b": b},
               "symbolic_layer_frozen_during_head_fit": True,
               "activation_definition": "post-ReLU, final hidden layer" if cfg.layer == -1
               else f"post-ReLU, hidden layer {cfg.layer}"}
    if cfg.run_direct_control:
        direct = run_direct(obs, split, target=target, inputs=inputs, settings=settings)
        metrics += [replace(m, target=f"{target}:direct_sr") for m in direct.metrics
                    if m.scope in ("observed_label", "structure_cost")]
        details["direct_control"] = {"equation": str(direct.model), "same_rows_and_budget": True}
        candidate_sets[f"{target}:direct_sr"] = direct.candidate_sets[target]
        selected[f"{target}:direct_sr"] = direct.selected[target]
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(layer.complexity(), runtime, None, target)
    return DiscoveryResult(
        kind="activation_distillation", model=layer, candidate_sets=candidate_sets,
        selected=selected, split=split, metrics=metrics, settings=settings, details=details,
        data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs),
                 "variables": [v.to_dict() for v in obs.variables]},
        runtime_seconds=runtime)
