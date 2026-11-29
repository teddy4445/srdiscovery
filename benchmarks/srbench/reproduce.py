"""Paper recipe execution (``srdiscovery reproduce papers/<study>``).

A recipe file (``smoke.yaml`` for the smoke profile, ``study.yaml`` for the
reference/paper profiles) declares the components it needs. If any is not
implemented in this checkout the command records an explicit
``unavailable`` status with the missing components and exits with code 3;
it never substitutes a stub.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from srdiscovery.experiments.store import environment_record, now_iso, write_json

#: Components implemented in this checkout (updated as work packages land).
IMPLEMENTED_COMPONENTS = frozenset({
    "workflow.feature_group_search",
    "search.grouped_feature_selection",
    "search.las_vegas",
    "search.consensus_gate",
    "automl.knn_surrogate",
    "generator.settling_sphere",
    "knowledge.llm_scorer",
    "knowledge.llm_replay_cache",
    "knowledge.units",
    "generator.friedman1",
    "distillation.output",
    "distillation.activation",
    "distillation.symbolic_layer_head",
    "teacher.knn",
    "teacher.poly_ridge",
    "teacher.mlp",
    "workflow.partial_observability",
    "data.masks",
    "reconstruction.gaussian_mixture",
    "reconstruction.gaussian_hmm",
    "generator.two_body_collision",
    "generator.damped_pendulum",
    "evaluation.tree_edit_distance",
    "evaluation.statistics",
    "dynamics.trajectory_smoothing",
    "dynamics.interface_event_detection",
    "dynamics.density_profile_fit",
    "generator.particle_interface_synthetic",
    "engine.native_gp",
    "workflow.direct_sr",
    "workflow.ode_rhs",
    "split.random_rows",
    "split.grouped",
    "split.temporal",
    "evaluation.prediction",
    "evaluation.structure",
    "evaluation.rollout",
    "dynamics.rollout_calibration",
    "generator.hooke_spring",
    "generator.simple_harmonic_oscillator",
    "search.in_search_objective",
    # simulators, graphs, closure, enrichment
    "reconstruction.gated_encoder",
    "reconstruction.ukf",
    "reconstruction.pinn",
    "ried.backward_latent_elimination",
    "generator.graph_ten_systems_subset",
    "graphs.spatiotemporal_builder",
    "graphs.gcn_autoencoder",
    "graphs.dual_representation_objective",
    "dynamics.pde_stencils",
    "dynamics.delay_history",
    "dynamics.discrete_map",
    "workflow.graph",
    "workflow.closure",
    "baseline.abaid",
    "data.field_batch",
    "enrichment.spatiotemporal_vae",
    "enrichment.conditional_latent_denoiser",
    "enrichment.heun_sampler",
    "enrichment.physics_residual_corrector",
    "generator.heat_conduction_field",
    "workflow.generative_enrichment",
    # SciMED
    "generator.scimed_original",
    "search.las_vegas_exhaustive",
    "scimed.reference_code_gates",
    "scimed.parsimony_grid",
    "data.input_noise",
    "report.modal_outcomes",
    # LLM-guided SR
    "generator.llm_sr_physics",
    "knowledge.llm_original_prompt",
    "data.gaussian_biased_noise",
    "evaluation.expression_tree_distance",
    # Table to graph
    "generator.graph_ten_systems",
    "graphs.gcn_paper_architecture",
    "graphs.general_dual_objective",
    "graphs.physics_regularizers",
    "graphs.latent_geometry",
    "data.noise_families",
    "experiments.train_fraction_axis",
    "reports.landscape",
    # RIED
    "generator.ried_systems",
    "reconstruction.ried_physics_models",
    "ried.appendix_cost",
    "ried.clean_encoder_noise_protocol",
    "ried.representative_masks",
    "experiments.variant_axis",
    # Diffusion enrichment
    "enrichment.trained_latent_corrector",
    "enrichment.physics_tracks",
    "generator.diffusion_tracks",
    # Distillation
    "distillation.response_surface",
    "datasets.pmlb_tables",
    # engines and protocols
    "engine.eql",
    "engine.pinn_sr",
    "generator.navier_stokes_obstacle",
    "ried.support_query_protocol",
})


def component_state(component: str) -> tuple[str, str | None]:
    """``implemented`` | ``dependency_missing`` (implemented, extra not installed) |
    ``not_implemented``. Engines are checked against the live registry."""
    if component.startswith("engine."):
        from srdiscovery.plugins import registry

        name = component.removeprefix("engine.")
        if name not in registry.names():
            return "not_implemented", None
        info = registry.info(name)
        return ("implemented", None) if info.available else ("dependency_missing", info.reason)
    if component == "automl.tpot_fitness":
        from srdiscovery.distillation.teachers import teacher_available

        ok, reason = teacher_available("tpot")
        return ("implemented", None) if ok else ("dependency_missing", reason)
    if component.startswith("teacher.") and component not in IMPLEMENTED_COMPONENTS:
        from srdiscovery.distillation.teachers import TEACHERS, teacher_available

        name = component.removeprefix("teacher.")
        if name not in TEACHERS:
            return "not_implemented", None
        ok, reason = teacher_available(name)
        return ("implemented", None) if ok else ("dependency_missing", reason)
    return ("implemented", None) if component in IMPLEMENTED_COMPONENTS else ("not_implemented", None)


RECIPE_FILES = {"smoke": "smoke.yaml", "reference": "study.yaml", "paper": "study.yaml"}


def load_recipe(paper_dir: str | Path, profile: str) -> dict:
    p = Path(paper_dir) / RECIPE_FILES[profile]
    if not p.is_file():
        raise FileNotFoundError(f"no {RECIPE_FILES[profile]} in {paper_dir}")
    with open(p, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or data.get("schema_version") != 1 or "recipe_id" not in data:
        raise ValueError(f"{p}: recipe needs schema_version: 1 and recipe_id")
    return data


def reproduce(paper_dir: str | Path, *, profile: str = "smoke", output: str | Path) -> int:
    recipe = load_recipe(paper_dir, profile)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    required = list(recipe.get("requires", []))
    missing, optional_missing = [], {}
    for c in required:
        state, reason = component_state(c)
        if state == "not_implemented":
            missing.append(c)
        elif state == "dependency_missing":
            optional_missing[c] = reason
    record = {
        "recipe_id": recipe["recipe_id"],
        "profile": profile,
        "checked": now_iso(),
        "required_components": required,
        "missing_components": missing,
        "missing_optional_dependencies": optional_missing,
        "external_blockers": recipe.get("external_blockers", []),
        "environment": environment_record(),
    }
    if missing or optional_missing or not (recipe.get("study") or recipe.get("studies")):
        record["status"] = "unavailable"
        parts = []
        if missing:
            parts.append(f"components not implemented in this checkout: {missing}")
        if optional_missing:
            parts.append(f"optional dependencies not installed: {sorted(optional_missing)}")
        record["reason"] = "; ".join(parts) or "recipe declares no runnable study for this profile"
        write_json(out / "reproduction_status.json", record)
        print(f"{recipe['recipe_id']} [{profile}]: UNAVAILABLE - {record['reason']}")
        for b in record["external_blockers"]:
            print(f"  external blocker: {b}")
        print(f"wrote {out / 'reproduction_status.json'}")
        return 3
    from srdiscovery.experiments.report import generate_report
    from srdiscovery.experiments.runner import run_study
    from srdiscovery.experiments.spec import load_study

    studies = ({"run": recipe["study"]} if recipe.get("study")
               else dict(recipe["studies"]))
    results, ok = {}, True
    for name, study in studies.items():
        spec = load_study(dict(study), profile=profile,
                          source_path=str(Path(paper_dir) / RECIPE_FILES[profile]))
        m = run_study(spec, output_dir=out / name, verbose=True)
        generate_report(out / name, out / name / "report")
        results[name] = {"status": m.status, "run": str(out / name), "trial_counts": m.counts}
        ok &= m.status == "completed"
        print(f"{recipe['recipe_id']} [{profile}] {name}: {m.status} {m.counts}")
    if list(results) == ["run"]:
        record.update(results["run"])
    else:
        record.update({"status": "completed" if ok else "completed_with_failures",
                       "studies": results})
    write_json(out / "reproduction_status.json", record)
    if list(results) == ["run"]:
        print(f"{recipe['recipe_id']} [{profile}]: {results['run']['status']} "
              f"{results['run']['trial_counts']}")
    return 0 if ok else 1
