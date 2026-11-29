"""Workflow dispatch for study trials beyond direct/dynamics SR."""

from __future__ import annotations

from pathlib import Path

from ..data.masks import MaskSpec
from ..evaluation.prediction import MetricRecord
from ..workflows.direct import DiscoveryResult, SearchSettings


def build_objective(spec, trial, problem, gen, out: Path):
    """Return ``(evaluator, info)`` for the trial's ``objective`` arm (None for default)."""
    name = trial.condition.get("objective", "default")
    if name == "default":
        return None, {}
    if spec.objectives[name].get("kind") == "units":
        return _unit_prior(spec.objectives[name], name, problem, gen)
    from ..knowledge.llm import (
        HeuristicProvider,
        LLMCandidatePenalty,
        LLMConfig,
        ReplayProvider,
        ScoreCache,
    )

    cfg = dict(spec.objectives[name])
    kind = cfg.pop("kind", "llm")
    if kind != "llm":
        raise ValueError(f"unknown objective kind {kind!r}")
    provider_kind = cfg.pop("provider", "replay")
    model_id = cfg.pop("model_id", "heuristic-standin")
    revision = cfg.pop("model_revision", "v1")
    fixture = cfg.pop("fixture", None)
    implausible = tuple(cfg.pop("implausible", ()))
    experiment = cfg.pop("experiment", None)
    columns = cfg.pop("columns", None)
    gt_source = cfg.pop("ground_truth", "reference")
    max_new_tokens = int(cfg.pop("max_new_tokens", 128))
    load_in_4bit = bool(cfg.pop("load_in_4bit", False))
    if columns == "from_generator":
        columns = {k: v for k, v in gen.metadata["column_descriptions"].items()
                   if k != problem.target}
    if experiment == "from_generator":
        experiment = gen.metadata["experiment_description"]
    from ..knowledge.llm.providers import MODEL_PRESETS

    model_id = MODEL_PRESETS.get(model_id, model_id)
    llm_cfg = LLMConfig.from_dict(cfg)
    units = {v.id: v.units for v in gen.observations.variables}
    if provider_kind == "heuristic":
        provider = HeuristicProvider(units=units, target=problem.target, implausible=implausible,
                                     model_id=model_id, model_revision=revision)
        cache = ScoreCache(out / "llm_cache" / f"{name}.jsonl")
    elif provider_kind == "replay":
        if not fixture:
            raise ValueError(f"objective {name!r}: replay provider needs a 'fixture' path")
        path = Path(fixture)
        if not path.is_absolute() and spec.base_dir is not None:
            path = spec.base_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"replay fixture not found: {path}")
        cache = ScoreCache(path, read_only=True)
        provider = ReplayProvider(model_id, revision, fixture_header=cache.header)
    elif provider_kind == "transformers":  # pragma: no cover - needs model weights
        from ..knowledge.llm.providers import TransformersProvider

        provider = TransformersProvider(model_id, revision,
                                        max_new_tokens=max_new_tokens,
                                        load_in_4bit=load_in_4bit)
        cache = ScoreCache(out / "llm_cache" / f"{name}.jsonl")
    else:
        raise ValueError(f"unknown provider {provider_kind!r} "
                         "(use 'heuristic', 'replay' or 'transformers')")
    gt = None
    if llm_cfg.allow_answer_disclosure and problem.target in gen.reference:
        gt = (gen.metadata["original_ground_truth_text"] if gt_source == "original_text"
              else str(gen.reference[problem.target]))
    ev = LLMCandidatePenalty(provider, cache, target=problem.target, config=llm_cfg,
                             columns=columns, experiment=experiment, ground_truth=gt)
    return ev, {"objective": name, "provider": provider_kind, "model_id": model_id,
                "model_revision": revision, "prompt_id": ev.template.prompt_id,
                "answer_disclosed": ev.answer_disclosed, "config": llm_cfg.to_dict(),
                "fixture": str(fixture) if fixture else None}


def _unit_prior(cfg: dict, name: str, problem, gen):
    from ..knowledge.priors import UnitPriorObjective

    units = {v.id: v.units for v in gen.observations.variables}
    units.update(cfg.get("units", {}))  # declared (or deliberately misleading) overrides
    ev = UnitPriorObjective(units, problem.target, mode=cfg.get("mode", "soft"),
                            weight=float(cfg.get("weight", 0.5)),
                            constant_policy=cfg.get("constant_policy", "dimensionless"))
    return ev, {"objective": name, "kind": "units", "mode": ev.mode, "weight": ev.weight,
                "constant_policy": ev.constant_policy,
                "prior_source": cfg.get("source", "declared"),
                "overrides": dict(cfg.get("units", {}))}


def finalize_objective(result: DiscoveryResult, evaluator, info: dict) -> None:
    if info.get("kind") == "units":
        st = evaluator.stats()
        result.details["objective"] = {**info, "stats": st}
        chk = evaluator.check(result.model.expression)
        result.metrics.append(MetricRecord("unit_consistent", float(
            chk.consistent and chk.matches_target is not False), "structure", "all",
            result.model.target, reference_source="declared_units"))
        result.metrics.append(MetricRecord("unit_violations_in_search", float(st["violations"]),
                                           "cost", "all", result.model.target))
        return
    stats = evaluator.stats.to_dict()
    result.details["objective"] = {**info, "stats": stats}
    for k in ("model_calls", "cache_hits", "replay_misses", "malformed", "fallback_neutral"):
        result.metrics.append(MetricRecord(k if k != "malformed" else "model_failures",
                                           float(stats[k]), "cost", "all", result.model.target,
                                           reference_source="measured"))
    scored = stats["model_calls"] + stats["cache_hits"]
    result.metrics.append(MetricRecord(
        "llm_failure_rate", (stats["malformed"] + stats["fallback_neutral"]) / scored
        if scored else None, "cost", "all", result.model.target, reference_source="measured",
        n=scored, unavailable_reason=None if scored else "no scored candidates"))
    result.metrics.append(MetricRecord(
        "llm_mean_latency_seconds", stats["latency_s"] / stats["model_calls"]
        if stats["model_calls"] else None, "cost", "all", result.model.target, units="s",
        reference_source="measured", n=stats["model_calls"],
        unavailable_reason=None if stats["model_calls"] else "no live model calls (replay)"))


def workflow_options_for(spec, workflow: str, condition: dict) -> dict:
    """``workflow_options[workflow]`` with the trial's ``variant`` (if any) deep-merged
    from ``workflow_options[workflow].variants[<name>]``."""
    from .spec import _deep_merge

    opts = dict(spec.workflow_options.get(workflow, {}))
    variants = opts.pop("variants", {}) or {}
    name = condition.get("variant")
    if name is not None:
        if name not in variants:
            raise ValueError(f"variant {name!r} not declared in workflow_options.{workflow}"
                             ".variants")
        opts = _deep_merge(opts, variants[name])
    return opts


def run_workflow(workflow: str, spec, trial, problem, obs, split, gen,
                 settings: SearchSettings) -> DiscoveryResult:
    opts = workflow_options_for(spec, workflow, trial.condition)
    ref = gen.reference.get(problem.target) if problem.target else None
    if workflow == "feature_group_search":
        from ..workflows.feature_groups import FeatureGroupSearchConfig, run_feature_group_search

        if opts.get("feature_groups") == "from_generator":
            opts["feature_groups"] = gen.metadata["feature_groups"]
        cfg = FeatureGroupSearchConfig.from_dict(opts)
        bits = trial.condition.get("knowledge")
        if bits:
            cfg = cfg.with_knowledge(bits)
        return run_feature_group_search(obs, split, target=problem.target, config=cfg, settings=settings,
                          reference=ref, reference_source=gen.reference_source,
                          structure_rtol=problem.structure_rtol)
    if workflow == "partial_observability":
        from ..workflows.partial_observability import run_partial_observability

        obs_id = trial.condition.get("observation", "full")
        recon = trial.condition.get("reconstruction", "none")
        if obs_id == "full":
            if recon != "none":
                raise ValueError("full observation with a reconstruction arm is not meaningful")
            mask, recon = MaskSpec("full", ()), "full"
        else:
            m = spec.masks[obs_id]
            mask = MaskSpec(obs_id, tuple(m["hidden"]), m.get("kind", "static"))
        ropts = dict(opts.get("reconstruction_options", {}).get(recon, {}))
        clean = None
        if opts.get("encoder_training", "same_data") == "clean" and trial.condition.get(
                "noise", 0.0):
            # noise-robustness protocol: encoder trained on the noise-free data
            clean = problem.generate(seed=trial.seeds["data"], noise=0.0,
                                     **dict(spec.problem_overrides.get(problem.problem_id,
                                                                       {}))).observations
        return run_partial_observability(obs, split, target=problem.target, mask=mask, reconstruction=recon,
                        reconstruction_options=ropts, settings=settings, reference=ref,
                        reference_source=gen.reference_source,
                        structure_rtol=problem.structure_rtol,
                        side_information=opts.get("side_information"),
                        latent_selection=opts.get("latent_selection"),
                        clean_observations=clean,
                        support_sample_ids=gen.metadata.get("support_sample_ids"),
                        static_latents=opts.get("static_latents", "auto"),
                        forecast=gen.metadata.get("forecast") if opts.get(
                            "forecast", True) else None)
    if workflow == "output_distillation":
        from ..workflows.distillation import OutputDistillationConfig, run_output_distillation

        if "teacher" in trial.condition:
            opts["teacher"] = trial.condition["teacher"]
            opts["teacher_options"] = dict(opts.get("teacher_options_by_teacher", {}).get(
                trial.condition["teacher"], opts.get("teacher_options", {})))
        opts.pop("teacher_options_by_teacher", None)
        if "target_mode" in trial.condition:
            opts["target_mode"] = trial.condition["target_mode"]
        return run_output_distillation(obs, split, target=problem.target,
                                       config=OutputDistillationConfig.from_dict(opts),
                                       settings=settings, reference=ref,
                                       reference_source=gen.reference_source)
    if workflow == "activation_distillation":
        from ..workflows.distillation import (
            ActivationDistillationConfig,
            run_activation_distillation,
        )

        if "teacher_options" in opts and "hidden" in opts["teacher_options"]:
            opts["teacher_options"]["hidden"] = tuple(opts["teacher_options"]["hidden"])
        return run_activation_distillation(obs, split, target=problem.target,
                                           config=ActivationDistillationConfig.from_dict(opts),
                                           settings=settings)
    if workflow == "graph":
        from ..workflows.graph import run_graph

        rep = trial.condition.get("representation", opts.pop("representation", "dual"))
        weights = dict(opts.get("weights_by_representation", {}).get(rep, opts.get("weights", {})))
        md = gen.metadata
        mode = opts.get("mode", md.get("graph_mode", "pde"))
        target = md.get("graph_target", problem.target or "u")
        feats = opts.get("features", md.get("graph_features", []))
        syms = opts.get("symmetries_by_problem", {}).get(
            problem.problem_id, opts.get("symmetries", problem.raw.get("symmetries", [])))
        return run_graph(obs, split, dx=md.get("dx", 0.0), bc=md.get("bc", "periodic"),
                         representation=rep, weights=weights or None,
                         encoder_options=opts.get("encoder_options"), settings=settings,
                         reference=gen.reference.get(target),
                         reference_source=gen.reference_source,
                         structure_rtol=problem.structure_rtol, mode=mode, target=target,
                         features=feats, symmetries=syms,
                         ic_window=float(opts.get("ic_window", 0.1)),
                         geometry=bool(opts.get("geometry", True)))
    if workflow == "closure":
        from ..workflows.closure import run_closure

        known = dict(gen.metadata["base_parameters"])
        kw = {k: opts[k] for k in ("eps_v", "window", "polyorder", "admissibility",
                                    "penalty_weights", "calibrate_models", "baseline",
                                    "max_train_calibration") if k in opts}
        return run_closure(obs, split, known=known, settings=settings,
                           reference=gen.reference.get("closure"),
                           reference_source=gen.reference_source,
                           structure_rtol=problem.structure_rtol, **kw)
    if workflow == "generative_enrichment" and gen.metadata.get("track", "heat_diffusivity") != \
            "heat_diffusivity":
        from ..workflows.generative_enrichment import run_generative_enrichment_track

        track = gen.metadata["track"]
        arm = trial.condition.get("enrichment", opts.get("enrichment", "generative_physics"))
        n_frames = int(trial.condition.get("retained_frames", opts.get("retained_frames", 4)))
        topts = dict(opts.get("track_options", {}).get(track, {}))
        pipe = _cached_track_pipeline(obs, split, gen, track, topts, opts, settings) if arm in (
            "generative", "generative_physics", "generative_only", "generative_physics_only") else None
        tgt = problem.target
        return run_generative_enrichment_track(
            obs, split, track=track, dx=gen.metadata["dx"], n_frames=n_frames, arm=arm,
            track_options=topts, pipeline=pipe,
            projection_options=opts.get("projection_options", {}).get(track),
            settings=settings, reference=gen.reference.get(tgt),
            reference_source=gen.reference_source, structure_rtol=problem.structure_rtol,
            retention_seed=int(opts.get("retention_seed", trial.seed)),
            max_rows_per_part=int(opts.get("max_rows_per_part", 1500)))
    if workflow == "generative_enrichment":
        from ..workflows.generative_enrichment import run_generative_enrichment

        arm = trial.condition.get("enrichment", opts.get("enrichment", "generative_physics"))
        n_frames = int(trial.condition.get("retained_frames", opts.get("retained_frames", 4)))
        pipe = _cached_pipeline(obs, split, gen, opts, settings) if arm in (
            "generative", "generative_physics", "generative_only", "generative_physics_only") else None
        return run_generative_enrichment(obs, split, dx=gen.metadata["dx"], n_frames=n_frames, arm=arm,
                             pipeline=pipe, settings=settings,
                             reference=gen.reference.get(problem.target),
                             reference_source=gen.reference_source,
                             structure_rtol=problem.structure_rtol,
                             retention_seed=int(opts.get("retention_seed", trial.seed)),
                             max_rows_per_part=int(opts.get("max_rows_per_part", 1500)))
    raise ValueError(f"unknown workflow {workflow!r}")


_PIPELINE_CACHE: dict[str, object] = {}


def _cached_pipeline(obs, split, gen, opts, settings):
    """Generator-library models are shared across arms and retention levels of the same
    data condition: content-keyed on (library rows fingerprint, options, seed)."""
    from .._seeding import stable_hash
    from ..data.fields import fields_2d
    from ..enrichment import EnrichmentPipeline

    rows = split.mask(obs, "train")
    key = stable_hash([obs.fingerprint(), sorted(obs.sample_ids[rows].tolist())[:5],
                       int(rows.sum()), opts.get("pipeline_options", {}), settings.seed])
    if key not in _PIPELINE_CACHE:
        lib = fields_2d(obs, ["u"], rows=rows)
        _PIPELINE_CACHE[key] = EnrichmentPipeline.fit(
            lib, dx=gen.metadata["dx"], seed=settings.seed, **dict(opts.get("pipeline_options", {})))
    return _PIPELINE_CACHE[key]


def _cached_track_pipeline(obs, split, gen, track, track_options, opts, settings):
    """Track pipelines are shared across arms and retention levels of one data condition."""
    from .._seeding import stable_hash
    from ..data.fields import fields_2d
    from ..enrichment import EnrichmentPipeline
    from ..enrichment.tracks import get_track

    tr = get_track(track, **track_options)
    rows = split.mask(obs, "train")
    popts = {"trained_corrector": {}, "anchor": "interpolation", "n_components": 16,
             "hidden": 128, **dict(opts.get("pipeline_options", {}))}
    key = stable_hash([obs.fingerprint(), track, sorted(obs.sample_ids[rows].tolist())[:5],
                       int(rows.sum()), popts, settings.seed])
    if key not in _PIPELINE_CACHE:
        ch = list(tr.channels)
        lib = fields_2d(obs, ch, rows=rows)
        _PIPELINE_CACHE[key] = EnrichmentPipeline.fit(
            lib, dx=gen.metadata["dx"], seed=settings.seed,
            channels=[ch.index(c) for c in tr.dynamic], **popts)
    return _PIPELINE_CACHE[key]
