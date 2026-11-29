"""One Python entry point per discovery capability.

Every function takes observations (an ``ObservationSet``, or columns as a mapping,
``pandas.DataFrame`` or ``pyarrow.Table`` together with ``target=``), an optional
explicit ``SplitPlan``, and the common search arguments (``engine``, ``grammar``,
``budget``, ``seed``, ``selection``, ``engine_options``). All return a
``FitResult`` whose ``details`` hold workflow-specific diagnostics.
A ``reference`` law, when given, reaches evaluation only — never search.

| Function | Capability |
|---|---|
| ``fit_feature_groups`` | grouped feature selection + AutoML + consensus SR |
| ``fit_partial_observability`` | SR with hidden variables and latent reconstruction |
| ``distill`` | SR students of a teacher (outputs or activations) |
| ``fit_graph`` | dual tabular–graph scoring |
| ``fit_enriched`` | generative enrichment of sparse fields, then SR |
| ``fit_closure`` | closure term inside a known motion equation |
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .api import FitResult, _settings, _wrap
from .data.masks import MaskSpec
from .data.schema import ObservationSet
from .data.split import SplitPlan, make_split
from .expressions.ast import Expr
from .expressions.parse import parse

__all__ = [
    "distill",
    "fit_closure",
    "fit_enriched",
    "fit_feature_groups",
    "fit_graph",
    "fit_partial_observability",
]

_SEARCH_ARGS = ("engine", "grammar", "seed", "budget", "selection", "engine_options")


def _observations(data: Any, target: str | None, **roles) -> ObservationSet:
    if isinstance(data, ObservationSet):
        return data
    return ObservationSet.from_columns(data, target=target, **roles)


def _prepare(data, target, split, split_policy, fractions, seed, reference, **roles):
    obs = _observations(data, target, **roles)
    split = split or make_split(obs, policy=split_policy, fractions=fractions, seed=seed)
    ref = parse(reference) if isinstance(reference, str) else reference
    return obs, split, ref, "user-supplied reference" if ref is not None else "none"


def _search(engine="native_gp", grammar=None, seed=0, budget=None, selection=None,
            engine_options=None):
    return _settings(engine, grammar, seed, budget, selection, engine_options)


def fit_feature_groups(
    data: Any,
    *,
    target: str,
    feature_groups: Sequence[Sequence[str]] | None = None,
    inputs: Sequence[str] | None = None,
    config: Any = None,
    knowledge: str | None = None,
    split: SplitPlan | None = None,
    split_policy: str | None = None,
    fractions: Mapping[str, float] | None = None,
    reference: str | Expr | None = None,
    engine: str = "native_gp",
    grammar=None,
    seed: int = 0,
    budget=None,
    selection=None,
    engine_options: dict | None = None,
    **options,
) -> FitResult:
    """Feature-group search (after SciMED, Keren et al. 2023).

    ``feature_groups`` lists physically equivalent alternatives (one is chosen per group).
    ``config`` is a ``FeatureGroupSearchConfig``
    or a dict; extra keyword ``options`` are merged into it (e.g. ``loss="mse_mae_max"``,
    ``gate_rule="t_test_or_consensus"``, ``automl={"model": "knn"}``, ``ga_runs=5``).
    ``knowledge`` switches insertion points off (e.g. ``"10110"``)."""
    from dataclasses import asdict

    from .workflows.feature_groups import FeatureGroupSearchConfig, run_feature_group_search

    obs, split, ref, src = _prepare(data, target, split, split_policy, fractions, seed, reference,
                                    inputs=inputs)
    base = asdict(config) if isinstance(config, FeatureGroupSearchConfig) else dict(config or {})
    if feature_groups is not None:
        base["feature_groups"] = [list(g) for g in feature_groups]
    cfg = FeatureGroupSearchConfig.from_dict({**base, **options})
    if knowledge:
        cfg = cfg.with_knowledge(knowledge)
    res = run_feature_group_search(
        obs, split, target=target, inputs=list(inputs) if inputs else None, config=cfg,
        settings=_search(engine, grammar, seed, budget, selection, engine_options),
        reference=ref, reference_source=src)
    return _wrap(res)


def fit_partial_observability(
    data: Any,
    *,
    target: str,
    hidden: Sequence[str] = (),
    hidden_kind: str = "static",
    reconstruction: str = "none",
    reconstruction_options: Mapping | None = None,
    side_information: Sequence[str] | None = None,
    latent_selection: Mapping | None = None,
    support_sample_ids: Sequence[str] | None = None,
    group: str | None = None,
    time: str | None = None,
    split: SplitPlan | None = None,
    split_policy: str | None = None,
    fractions: Mapping[str, float] | None = None,
    reference: str | Expr | None = None,
    engine: str = "native_gp",
    grammar=None,
    seed: int = 0,
    budget=None,
    selection=None,
    engine_options: dict | None = None,
) -> FitResult:
    """SR when some variables are unobserved (after RIED).

    ``hidden`` columns are masked before search; ``reconstruction`` estimates latent
    substitutes from the observed data: ``none`` (observed-only), ``gaussian_mixture``
    (independent events), ``gaussian_hmm`` / ``gated_encoder`` (trajectories), ``ukf`` /
    ``pinn`` (with ``reconstruction_options={"model": <declared system>}``) or a
    ``srdiscovery.reconstructors`` plugin. ``latent_selection`` enables greedy latent
    elimination (e.g. ``{"delta_variant": "strict", "reps": 2}``)."""
    from .workflows.partial_observability import run_partial_observability

    obs, split, ref, src = _prepare(data, target, split, split_policy, fractions, seed, reference,
                                    group=group, time=time)
    if hidden:
        mask = MaskSpec("hidden", tuple(hidden), hidden_kind)
    else:
        if reconstruction not in ("none", "full"):
            raise ValueError("a reconstruction arm needs hidden variables")
        mask, reconstruction = MaskSpec("full", ()), "full"
    res = run_partial_observability(
        obs, split, target=target, mask=mask, reconstruction=reconstruction,
        reconstruction_options=dict(reconstruction_options or {}),
        settings=_search(engine, grammar, seed, budget, selection, engine_options),
        reference=ref, reference_source=src,
        side_information=list(side_information) if side_information else None,
        latent_selection=latent_selection,
        support_sample_ids=list(support_sample_ids) if support_sample_ids else None)
    return _wrap(res)


def distill(
    data: Any,
    *,
    target: str,
    mode: str = "output",
    teacher: str = "knn",
    teacher_options: Mapping | None = None,
    target_mode: str = "in_sample",
    inputs: Sequence[str] | None = None,
    split: SplitPlan | None = None,
    split_policy: str | None = None,
    fractions: Mapping[str, float] | None = None,
    reference: str | Expr | None = None,
    engine: str = "native_gp",
    grammar=None,
    seed: int = 0,
    budget=None,
    selection=None,
    engine_options: dict | None = None,
    **options,
) -> FitResult:
    """Distil a teacher model into equations.

    ``mode="output"``: SR on the teacher's predictions (``target_mode`` ``in_sample`` or
    ``cross_fit``; teachers ``knn``, ``poly_ridge``, ``mlp``, ``random_forest``, ``xgboost``,
    ``xgboost_tpot``, …). ``mode="activation"``: an MLP teacher is fitted and SR recovers its
    last hidden-layer activations, then a linear head combines them (``teacher_options``
    such as ``{"hidden": (8, 8), "epochs": 150}``). Extra ``options`` go to the config."""
    from .workflows.distillation import (
        ActivationDistillationConfig,
        OutputDistillationConfig,
        run_activation_distillation,
        run_output_distillation,
    )

    obs, split, ref, src = _prepare(data, target, split, split_policy, fractions, seed, reference,
                                    inputs=inputs)
    settings = _search(engine, grammar, seed, budget, selection, engine_options)
    ins = list(inputs) if inputs else None
    if mode == "output":
        ocfg = OutputDistillationConfig.from_dict({"teacher": teacher, "target_mode": target_mode,
                                                  "teacher_options": dict(teacher_options or {}),
                                                  **options})
        res = run_output_distillation(obs, split, target=target, inputs=ins, config=ocfg,
                                      settings=settings, reference=ref, reference_source=src)
    elif mode == "activation":
        topts = dict(teacher_options or {})
        if "hidden" in topts:
            topts["hidden"] = tuple(topts["hidden"])
        acfg = ActivationDistillationConfig.from_dict(
            {**({"teacher_options": topts} if topts else {}), **options})
        res = run_activation_distillation(obs, split, target=target, inputs=ins, config=acfg,
                                          settings=settings)
    else:
        raise ValueError("mode must be 'output' or 'activation'")
    return _wrap(res)


def fit_graph(
    data: Any,
    *,
    target: str,
    mode: str = "tabular",
    representation: str = "dual",
    features: Sequence[str] | None = None,
    weights: Mapping[str, float] | None = None,
    encoder_options: Mapping | None = None,
    symmetries: Sequence[Mapping] | None = None,
    dx: float = 0.0,
    bc: str = "periodic",
    group: str | None = None,
    time: str | None = None,
    states: Sequence[str] | None = None,
    split: SplitPlan | None = None,
    split_policy: str | None = None,
    fractions: Mapping[str, float] | None = None,
    reference: str | Expr | None = None,
    engine: str = "native_gp",
    grammar=None,
    seed: int = 0,
    budget=None,
    selection=None,
    engine_options: dict | None = None,
) -> FitResult:
    """SR scored on a tabular, dual (tabular + graph) or graph-only objective (after
    Lazebnik & Liberzon, table-to-graph SR).

    ``mode``: ``tabular`` (kNN graph over inputs, ``y = f(X)``), ``trajectory`` (temporal
    chain per run, ``ds/dt = f(s, z)``; pass ``group`` and ``time``) or ``pde`` (1-D field
    ``u(x, t)``, ``u_t = f(u, u_x, u_xx, …)``; pass ``dx`` and ``bc``). ``weights`` combine
    ``raw``, ``derivative``, ``node``, ``mmd`` and physics terms (``symm``, ``bc``,
    ``constants``); ``encoder_options`` configure the graph autoencoder
    (``architecture="gcn"`` by default)."""
    from .workflows.graph import run_graph

    if mode == "trajectory" and states is None:
        states = [target]
    obs, split, ref, src = _prepare(data, None if mode != "tabular" else target, split,
                                    split_policy, fractions, seed, reference, group=group,
                                    time=time, states=states if mode == "trajectory" else None)
    if features is None and mode != "pde":
        # default: every input; in trajectory mode the other states come first
        others = [v.id for v in obs.variables if v.role == "state" and v.id != target]
        features = [*(others if mode == "trajectory" else []), *obs.ids_with_role("input")]
    res = run_graph(obs, split, dx=dx, bc=bc, representation=representation,
                    weights=dict(weights) if weights else None,
                    encoder_options=dict(encoder_options) if encoder_options else None,
                    settings=_search(engine, grammar, seed, budget, selection, engine_options),
                    reference=ref, reference_source=src, mode=mode, target=target,
                    features=list(features or []), symmetries=[dict(s) for s in symmetries or []])
    return _wrap(res)


def fit_enriched(
    obs: ObservationSet,
    *,
    dx: float,
    retained_frames: int = 4,
    arm: str = "generative_physics",
    track: str | None = None,
    track_options: Mapping | None = None,
    pipeline_options: Mapping | None = None,
    split: SplitPlan | None = None,
    fractions: Mapping[str, float] | None = None,
    reference: str | Expr | None = None,
    engine: str = "native_gp",
    grammar=None,
    seed: int = 0,
    budget=None,
    selection=None,
    engine_options: dict | None = None,
) -> FitResult:
    """Generative enrichment of sparsely observed 2-D fields, then SR (after PhysLDM).

    ``obs`` holds fields on a grid (one run per group; see
    ``srdiscovery.data.fields``). Training runs form the generator library;
    validation runs keep only ``retained_frames`` frames, which the ``arm`` fills in:
    ``real_only``, ``interpolation``, ``generative``, ``generative_physics``,
    ``generative_only`` or ``generative_physics_only``. ``track`` selects a physics track
    (``heat_fourier``, ``navier_stokes``, ``gravity_potential``,
    ``navier_stokes_obstacle``); without it the scalar heat-diffusivity path is used."""
    from .data.fields import fields_2d
    from .enrichment import EnrichmentPipeline
    from .workflows.generative_enrichment import (
        run_generative_enrichment,
        run_generative_enrichment_track,
    )

    split = split or make_split(obs, policy="grouped", fractions=fractions, seed=seed)
    ref = parse(reference) if isinstance(reference, str) else reference
    src = "user-supplied reference" if ref is not None else "none"
    settings = _search(engine, grammar, seed, budget, selection, engine_options)
    generative = arm.startswith("generative")
    rows = split.mask(obs, "train")
    if track is None:
        pipe = EnrichmentPipeline.fit(fields_2d(obs, ["u"], rows=rows), dx=dx, seed=seed,
                                      **dict(pipeline_options or {})) if generative else None
        res = run_generative_enrichment(obs, split, dx=dx, n_frames=retained_frames, arm=arm,
                                        pipeline=pipe, settings=settings, reference=ref,
                                        reference_source=src, retention_seed=seed)
        return _wrap(res)
    from .enrichment.tracks import get_track

    tr = get_track(track, **dict(track_options or {}))
    pipe = None
    if generative:
        ch = list(tr.channels)
        popts = {"trained_corrector": {}, "anchor": "interpolation", "n_components": 16,
                 "hidden": 128, **dict(pipeline_options or {})}
        pipe = EnrichmentPipeline.fit(fields_2d(obs, ch, rows=rows), dx=dx, seed=seed,
                                      channels=[ch.index(c) for c in tr.dynamic], **popts)
    res = run_generative_enrichment_track(
        obs, split, track=track, dx=dx, n_frames=retained_frames, arm=arm,
        track_options=dict(track_options or {}), pipeline=pipe, settings=settings,
        reference=ref, reference_source=src, retention_seed=seed)
    return _wrap(res)


def fit_closure(
    obs: ObservationSet,
    *,
    known: Mapping[str, float],
    split: SplitPlan | None = None,
    fractions: Mapping[str, float] | None = None,
    reference: str | Expr | None = None,
    engine: str = "native_gp",
    grammar=None,
    seed: int = 0,
    budget=None,
    selection=None,
    engine_options: dict | None = None,
    **options,
) -> FitResult:
    """Discover a closure term inside a known motion equation for particles crossing a
    density interface. ``obs`` holds trajectories (``group`` = particle run); ``known``
    gives the fixed physical parameters of the motion model. Extra ``options``:
    ``eps_v``, ``window``, ``polyorder``, ``admissibility``, ``penalty_weights``,
    ``calibrate_models``, ``baseline``, ``max_train_calibration``."""
    from .workflows.closure import run_closure

    split = split or make_split(obs, policy="grouped", fractions=fractions, seed=seed)
    ref = parse(reference) if isinstance(reference, str) else reference
    res = run_closure(obs, split, known=dict(known),
                      settings=_search(engine, grammar, seed, budget, selection, engine_options),
                      reference=ref,
                      reference_source="user-supplied reference" if ref is not None else "none",
                      **options)
    return _wrap(res)
