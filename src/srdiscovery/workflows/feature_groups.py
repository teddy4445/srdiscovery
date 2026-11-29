"""Feature-group search workflow (after SciMED; Keren, Liberzon & Lazebnik 2023).

Components (each can be switched off):

1. grouped genetic feature selection with AutoML fitness (training rows, K-fold);
2. AutoML surrogate on the training rows, used for (a) the AutoML–SR performance
   gap diagnostic and (b) optional data enrichment: synthetic samples drawn
   inside the training support, labelled by a bootstrap ensemble, kept only
   if the ensemble agrees (stability gate), added to the **training rows
   only** with lineage ``synthetic``;
3. repeated GA-based SR with a structural consensus gate (fraction χ of runs
   sharing the selected structure) and a validation quality gate;
4. Las Vegas full-binary-tree SR as the fallback when a gate fails (or
   always, when ``lv.mode == "always"``).

Knowledge insertion points: ``feature_groups``, ``loss``, ``feature_weights``,
``sampling_policy`` (LV), ``structural_constraints.must_include``.

Gate rules (``gate_rule``):

* ``"r2"`` (default): consensus fraction χ and a validation-R² quality gate;
* ``"t_test_or_consensus"``: run the Las Vegas component when the mean two-sample t-test p-value between labels
  and GA-SR predictions is below ``p_value_threshold`` (default 0.8) **or** no
  structure repeats in at least χ = 60% of the runs. The t-test uses the validation
  partition, so test rows stay unseen.

``ga_parsimony`` may be a list (e.g. a 0.01–0.025 grid): each GA run tries every
value and keeps the one that is best on validation.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .._seeding import derive_seed
from ..data.schema import ObservationSet, VariableSpec
from ..data.split import SplitPlan
from ..distillation.teachers import make_teacher
from ..evaluation.evidence import EvaluationContext, EvidenceEvaluator
from ..evaluation.prediction import MetricRecord, prediction_metrics, r2
from ..expressions.ast import Call, Const, Expr
from ..expressions.models import EquationModel
from ..expressions.normalize import simplify
from ..expressions.operators import Grammar
from ..search.native.feature_selection import GroupedGeneticFeatureSelector
from ..search.native.genetic import GeneticProgramSearch
from ..search.native.las_vegas import LasVegasTreeSearch
from ..search.objectives import ConstrainedObjective, LossObjective
from ..search.protocol import ScoringContext, SearchBudget, SearchProblem
from ..search.selection import SelectionPolicy
from .direct import DiscoveryResult, SearchSettings, _cost_metrics

KNOWLEDGE_POINTS = ("feature_groups", "loss", "feature_weights", "sampling_policy",
                    "structural_constraints")


def knowledge_combinations() -> list[str]:
    """All 2^5 on/off combinations of the five insertion points ."""
    return ["".join(bits) for bits in product("01", repeat=len(KNOWLEDGE_POINTS))]


@dataclass
class FeatureGroupSearchConfig:
    feature_groups: list[list[str]] | None = None
    fixed_features: list[str] = field(default_factory=list)
    loss: str = "nmse"
    feature_weights: dict[str, float] = field(default_factory=dict)
    sampling_policy: dict | None = None
    structural_constraints: dict = field(default_factory=dict)
    automl: dict = field(default_factory=lambda: {"model": "knn", "options": {"k": 3}})
    feature_selection: dict = field(default_factory=lambda: {"population": 16, "generations": 6,
                                                             "folds": 5})
    enrichment: dict | None = None
    ga_runs: int = 5
    consensus_fraction: float = 0.6
    quality_r2: float = 0.9
    lv: dict = field(default_factory=lambda: {"mode": "fallback", "max_leaves": 4,
                                              "n_samples": 1500})
    gap: dict = field(default_factory=lambda: {"automl_r2_min": 0.8, "min_gap": 0.3})
    gate_rule: str = "r2"
    p_value_threshold: float = 0.8
    ga_parsimony: float | list[float] | None = None

    def __post_init__(self) -> None:
        from .._deprecations import resolve

        self.loss = resolve("loss", self.loss, stacklevel=4)
        self.gate_rule = resolve("gate_rule", self.gate_rule, stacklevel=4)

    @classmethod
    def from_dict(cls, d: dict | None) -> FeatureGroupSearchConfig:
        return cls(**(d or {}))

    def with_knowledge(self, bits: str) -> FeatureGroupSearchConfig:
        """Switch insertion points off where ``bits`` has a 0 (order: KNOWLEDGE_POINTS)."""
        if len(bits) != len(KNOWLEDGE_POINTS) or set(bits) - {"0", "1"}:
            raise ValueError(f"knowledge bits must be {len(KNOWLEDGE_POINTS)} characters of 0/1")
        from dataclasses import replace

        on = dict(zip(KNOWLEDGE_POINTS, (b == "1" for b in bits)))
        return replace(
            self, feature_groups=self.feature_groups if on["feature_groups"] else None,
            loss=self.loss if on["loss"] else "nmse",
            feature_weights=self.feature_weights if on["feature_weights"] else {},
            sampling_policy=self.sampling_policy if on["sampling_policy"] else None,
            structural_constraints=self.structural_constraints if on["structural_constraints"]
            else {})

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def structure_key(expr: Expr) -> str:
    """Structure with every constant masked and the arguments of commutative operators
    sorted (for consensus between runs: ``k*x`` and ``x*k`` count as one structure)."""

    def rec(n: Expr) -> Expr:
        if isinstance(n, Const):
            return Const(1.0)
        if isinstance(n, Call):
            args = tuple(rec(a) for a in n.args)
            if n.op in ("add", "mul", "max", "min"):
                args = tuple(sorted(args, key=lambda a: a.key()))
            return Call(n.op, args)
        return n

    return rec(simplify(expr)).key()


def _enrich(Xtr: np.ndarray, ytr: np.ndarray, cfg: dict, automl: dict, seed: int, names: list[str]):
    rng = np.random.default_rng(seed)
    n = int(cfg.get("n_samples", 100))
    dist = cfg.get("distribution", "local")
    if dist == "radius":
        # sampling radius r (here a fraction of each feature's training range,
        # default 7.5%) around existing training points
        r = float(cfg.get("radius", 0.075))
        base = Xtr[rng.integers(len(Xtr), size=n)]
        Xs = base + rng.uniform(-r, r, base.shape) * (Xtr.max(0) - Xtr.min(0))
        Xs = np.clip(Xs, Xtr.min(0), Xtr.max(0))
    elif dist == "uniform_box":
        lo, hi = Xtr.min(0), Xtr.max(0)
        Xs = rng.uniform(lo, hi, (n, Xtr.shape[1]))
    elif dist == "local":
        base = Xtr[rng.integers(len(Xtr), size=n)]
        Xs = base + rng.normal(0, float(cfg.get("local_scale", 0.05)), base.shape) * Xtr.std(0)
        Xs = np.clip(Xs, Xtr.min(0), Xtr.max(0))
    else:
        raise ValueError("enrichment distribution must be 'radius', 'uniform_box' or 'local'")
    preds = []
    for _ in range(int(cfg.get("n_bootstrap", 5))):
        idx = rng.integers(len(Xtr), size=len(Xtr))
        preds.append(make_teacher(automl["model"], **automl.get("options", {}))
                     .fit(Xtr[idx], ytr[idx]).predict(Xs))
    P = np.array(preds)
    mean, sd = P.mean(0), P.std(0)
    rel = sd / max(float(np.std(ytr)), 1e-12)
    keep = rel <= float(cfg.get("stability_max_rel_std", 0.05))
    return Xs[keep], mean[keep], {"requested": n, "kept": int(keep.sum()), "distribution": dist,
                                  "stability_max_rel_std": cfg.get("stability_max_rel_std", 0.05),
                                  "median_rel_std": float(np.median(rel)) if len(rel) else None}


def run_feature_group_search(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    target: str,
    inputs: list[str] | None = None,
    config: FeatureGroupSearchConfig | None = None,
    settings: SearchSettings | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.05,
) -> DiscoveryResult:
    t0 = time.perf_counter()
    cfg = config or FeatureGroupSearchConfig()
    settings = settings or SearchSettings()
    split.check_covers(obs)
    inputs = list(inputs) if inputs is not None else obs.ids_with_role("input")
    m_tr, m_va, m_te = (split.mask(obs, p) for p in ("train", "validation", "test"))
    y = obs.columns[target]
    details: dict = {"config": cfg.to_dict(), "gates": {}}

    # 1. feature selection (training rows only)
    selected = list(inputs)
    if cfg.feature_groups:
        fs = GroupedGeneticFeatureSelector(
            groups=cfg.feature_groups, fixed=cfg.fixed_features, model=cfg.automl["model"],
            model_options=cfg.automl.get("options", {}), seed=derive_seed(settings.seed, "fs"),
            **cfg.feature_selection).select(obs.bindings(inputs, m_tr), y[m_tr])
        selected = fs.selected
        details["feature_selection"] = fs.to_dict()
    else:
        details["feature_selection"] = {"selected": selected, "enabled": False}
    for f in cfg.structural_constraints.get("must_include", []):
        if f not in selected:
            selected.append(f)

    def mat(mask):
        return np.column_stack([obs.columns[c][mask] for c in selected])

    # 2. AutoML surrogate
    automl = make_teacher(cfg.automl["model"], **cfg.automl.get("options", {}))
    automl.fit(mat(m_tr), y[m_tr])
    automl_val_r2 = float(r2(automl.predict(mat(m_va)), y[m_va])) if m_va.any() else float("nan")
    details["automl"] = {**automl.describe(), "validation_r2": automl_val_r2}

    train_b = {c: obs.columns[c][m_tr] for c in selected}
    y_train = y[m_tr]
    if cfg.enrichment:
        Xs, ys, info = _enrich(mat(m_tr), y[m_tr], cfg.enrichment, cfg.automl,
                               derive_seed(settings.seed, "enrichment"), selected)
        train_b = {c: np.concatenate([train_b[c], Xs[:, i]]) for i, c in enumerate(selected)}
        y_train = np.concatenate([y_train, ys])
        details["enrichment"] = {**info, "added_to": "train", "lineage": {
            "origin": "synthetic", "transform": f"automl:{cfg.automl['model']}/bootstrap"}}

    grammar = settings.grammar
    if cfg.feature_weights:
        grammar = Grammar(**{**grammar.to_dict(), "terminal_weights": {**grammar.terminal_weights,
                                                                        **cfg.feature_weights},
                             "constant_range": tuple(grammar.constant_range)})
    problem = SearchProblem(train=train_b, y_train=y_train, variables=tuple(selected), target=target,
                            validation={c: obs.columns[c][m_va] for c in selected},
                            y_validation=y[m_va], grammar=grammar,
                            units={c: obs.var(c).units for c in selected})
    base_pars = float(settings.engine_options.get("parsimony", 1e-3))
    must = tuple(cfg.structural_constraints.get("must_include", []))

    def make_objective(parsimony: float):
        o = LossObjective(cfg.loss, parsimony)
        return ConstrainedObjective(o, must) if must else o

    objective = make_objective(base_pars)
    if cfg.gate_rule not in ("r2", "t_test_or_consensus"):
        raise ValueError("gate_rule must be 'r2' or 't_test_or_consensus'")
    val_ctx = ScoringContext(problem.validation, problem.y_validation, "validation", grammar)
    policy = settings.selection

    def pick(cs):
        for c in cs.candidates:
            c.validation = objective.score(c.expression, val_ctx)
        valid = [c for c in cs.candidates if c.validation.valid]
        return policy.select(valid) if valid else None, valid

    # 3. repeated GA-SR with consensus + quality gates
    from scipy import stats

    grid = (list(cfg.ga_parsimony) if isinstance(cfg.ga_parsimony, list | tuple)
            else [float(cfg.ga_parsimony)] if cfg.ga_parsimony is not None else [None])
    yv = y[m_va]
    vb = {c: obs.columns[c][m_va] for c in selected}
    runs, chosen, pvals = [], [], []
    for r in range(cfg.ga_runs):
        best_run = None
        for pars in grid:
            obj = make_objective(pars) if pars is not None else objective
            eng_opts = {**settings.engine_options, **({"parsimony": pars} if pars is not None
                                                       else {})}
            cs = GeneticProgramSearch(eng_opts).search(
                problem, settings.budget, seed=derive_seed(settings.seed, "ga", r), evaluator=obj)
            i, valid = pick(cs)
            if i is None:
                continue
            c = valid[i]
            if best_run is None or c.validation.terms.get("nmse", np.inf) < \
                    best_run[0].validation.terms.get("nmse", np.inf):
                best_run = (c, cs, pars)
        if best_run is None:
            runs.append({"run": r, "status": "no_valid_candidate"})
            continue
        c, cs, pars = best_run
        chosen.append(c)
        from ..expressions.evaluate import evaluate as _ev

        with np.errstate(all="ignore"):
            pv = float(stats.ttest_ind(yv, _ev(c.expression, vb)).pvalue) if m_va.sum() > 2 \
                else float("nan")
        pvals.append(pv)
        runs.append({"run": r, "equation": str(c.expression), "structure": structure_key(c.expression),
                     "validation_nmse": c.validation.terms.get("nmse"), "parsimony": pars,
                     "t_test_p_value": pv})
    counts = Counter(x["structure"] for x in runs if "structure" in x)
    top, top_n = (counts.most_common(1)[0] if counts else (None, 0))
    frac = top_n / max(cfg.ga_runs, 1)
    best_ga = min((c for c in chosen if structure_key(c.expression) == top),
                  key=lambda c: (c.validation.terms.get("nmse", np.inf), c.complexity), default=None)
    ga_r2 = 1 - best_ga.validation.terms["nmse"] if best_ga is not None else float("nan")
    consensus_ok = frac >= cfg.consensus_fraction
    mean_p = float(np.nanmean(pvals)) if pvals and np.isfinite(pvals).any() else float("nan")
    if cfg.gate_rule == "t_test_or_consensus":
        quality_ok = bool(np.isfinite(mean_p) and mean_p >= cfg.p_value_threshold)
    else:
        quality_ok = bool(np.isfinite(ga_r2) and ga_r2 >= cfg.quality_r2)
    details["ga_runs"] = runs
    details["gates"]["consensus"] = {"passed": consensus_ok, "fraction": frac,
                                     "threshold": cfg.consensus_fraction, "structure": top}
    details["gates"]["quality"] = {
        "passed": quality_ok, "rule": cfg.gate_rule, "validation_r2": ga_r2,
        "mean_t_test_p_value": mean_p,
        "threshold": cfg.p_value_threshold if cfg.gate_rule == "t_test_or_consensus" else cfg.quality_r2}

    # 4. Las Vegas fallback
    final, source = best_ga, "ga"
    lv_mode = cfg.lv.get("mode", "fallback")
    if lv_mode == "always" or (lv_mode == "fallback" and not (consensus_ok and quality_ok)):
        lv = LasVegasTreeSearch(max_leaves=int(cfg.lv.get("max_leaves", 4)),
                                n_samples=int(cfg.lv.get("n_samples", 1500)),
                                sampling_policy=cfg.sampling_policy, must_include=must,
                                parsimony=base_pars,
                                enumeration=cfg.lv.get("enumeration", "random"),
                                size_range=tuple(cfg.lv.get("size_range", (5,))))
        lcs = lv.search(problem, SearchBudget(max_generations=None),
                        seed=derive_seed(settings.seed, "lv"), evaluator=objective)
        i, valid = pick(lcs)
        lv_best = valid[i] if i is not None else None
        details["_lv_best"] = lv_best
        details["las_vegas"] = {"ran": True, "reason": "always" if lv_mode == "always" else
                                "gate_failed", "best": str(lv_best.expression) if lv_best else None,
                                "evaluations": lcs.budget_used.get("evaluations"),
                                "policy_samples": lcs.budget_used.get("policy_samples"),
                                "trace": lcs.trace}
        # The fallback result replaces the GA result unless the GA result is
        # strictly better on validation (both judged by the same policy).
        if lv_best is not None:
            if final is None:
                final, source = lv_best, "las_vegas"
            else:
                pair = [final, lv_best]
                if policy.select(pair) == 1:
                    final, source = lv_best, "las_vegas"
        cs_final = lcs
    else:
        details["las_vegas"] = {"ran": False}
        cs_final = cs
    if final is None:
        raise RuntimeError("feature-group search produced no valid candidate")
    lv_best_cand = details.pop("_lv_best", None)
    domain = {c: (float(np.min(train_b[c])), float(np.max(train_b[c]))) for c in selected}
    model = EquationModel(final.expression, target, tuple(selected), units={
        c: obs.var(c).units for c in [*selected, target]}, domain=domain,
        metadata={"engine": "feature_group_search", "component": source, "seed": settings.seed,
                  "fitted_on": "train" + ("+synthetic" if cfg.enrichment else ""),
                  "selected_on": "validation"})
    sr_val_r2 = float(r2(model.evaluate({c: obs.columns[c][m_va] for c in selected}), y[m_va]))
    gap = automl_val_r2 - sr_val_r2
    flagged = automl_val_r2 >= cfg.gap["automl_r2_min"] and gap >= cfg.gap["min_gap"]
    details["performance_gap"] = {
        "automl_validation_r2": automl_val_r2, "sr_validation_r2": sr_val_r2, "gap": gap,
        "flagged": bool(flagged),
        "interpretation": ("AutoML fits well but no compact equation does: features may be "
                           "insufficient (missing variable) or the search limited")
        if flagged else "no AutoML-SR gap beyond threshold"}
    units = obs.var(target).units
    metrics: list[MetricRecord] = []
    for part, mask in (("train", m_tr), ("validation", m_va)):
        metrics += prediction_metrics(model.evaluate({c: obs.columns[c][mask] for c in selected}),
                                      y[mask], split=part, target=target, units=units)
    if m_te.any():
        tb = {c: obs.columns[c][m_te] for c in selected}
        dom = {**tb, **{c: obs.columns[c][m_te] for c in obs.columns if c != target}}
        rep = EvidenceEvaluator(structure_rtol=structure_rtol).evaluate(
            model, EvaluationContext("test", tb, y[m_te], reference, reference_source, domain=dom,
                                     units=units))
        metrics += rep.metrics
        details.update(rep.details)
        metrics.append(MetricRecord("automl_r2", float(r2(automl.predict(mat(m_te)), y[m_te])),
                                    "observed_label", "test", target, reference_source="automl"))
        # per-component outcome (experiment G reports GA-SR and LV-SR separately)
        if reference is not None:
            from ..evaluation.structure import structure_metrics

            comp = {"ga": best_ga, "las_vegas": lv_best_cand}
            for name, cand in comp.items():
                if cand is None:
                    continue
                recs, _ = structure_metrics(cand.expression, reference, dom,
                                            target=f"{target}:{name}", split="test",
                                            reference_source=reference_source,
                                            rtol=structure_rtol)
                metrics += [m for m in recs if m.metric == "structure_recovered"]
    metrics.append(MetricRecord("performance_gap", float(gap), "diagnostic", "validation", target,
                                reference_source="automl_vs_sr"))
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(model.complexity(), runtime, None, target)
    sel_index = next(i for i, c in enumerate(cs_final.candidates) if c.key == final.key) \
        if any(c.key == final.key for c in cs_final.candidates) else 0
    if not any(c.key == final.key for c in cs_final.candidates):
        cs_final.candidates.insert(0, final)
    return DiscoveryResult(
        kind="feature_group_search", model=model, candidate_sets={target: cs_final}, selected={target: sel_index},
        split=split, metrics=metrics, settings=settings, details=details,
        data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs),
                 "variables": [v.to_dict() for v in obs.variables],
                 "lineage": obs.lineage.to_dict()},
        runtime_seconds=runtime)


__all__ = ["KNOWLEDGE_POINTS", "FeatureGroupSearchConfig", "VariableSpec", "knowledge_combinations",
           "run_feature_group_search", "structure_key", "SelectionPolicy"]
