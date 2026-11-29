"""Independent audit checks: exercise the public API/CLI and verify mechanisms
from persisted artifacts. Writes a JSON evidence file.

Usage (from the repository root):
    uv run python benchmarks/tools/audit_checks.py --out benchmarks/docs/audit_evidence/audit_checks.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLI = [sys.executable, "-m", "srdiscovery"]


def sh(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([*CLI, *args], cwd=cwd, capture_output=True, text=True)


def check(results: dict, name: str, ok: bool, **evidence) -> None:
    results[name] = {"pass": bool(ok), **evidence}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    import srdiscovery
    from srdiscovery.experiments.store import read_json, read_jsonl
    from srdiscovery.search import ErrorComplexityObjective, ScoreBreakdown, SelectionPolicy
    from srdiscovery.search.native import genetic
    from srdiscovery.search.protocol import Candidate
    from srdiscovery.systems import load_problem

    R: dict = {}
    tmp = Path(tempfile.mkdtemp(prefix="srd_audit_"))

    # 1. Hooke via installed CLI: artifacts and selection provenance
    out = tmp / "hooke"
    p = sh("fit", "examples/data/hooke.csv", "--target", "force", "--engine", "native_gp",
           "--seed", "11", "--output", str(out), "--reference=-(k*x)")
    cands = read_jsonl(out / "candidates.jsonl")
    sel = [c for c in cands if c["selected"]]
    splits = pq.read_table(out / "splits.parquet").to_pylist()
    parts = {}
    for r in splits:
        parts.setdefault(r["partition"], set()).add(r["unit_id"])
    disjoint = not (parts["train"] & parts["test"]) and not (parts["validation"] & parts["test"])
    # recompute selection from stored validation scores only
    cobjs = [Candidate.from_dict(c) for c in cands]
    recomputed = SelectionPolicy.from_dict(read_json(out / "selected_equation.json")["selection"]
                                           ["force"]["policy"]).select(cobjs)
    metrics = read_json(out / "metrics.json")
    struct_splits = {m["split"] for m in metrics if m["scope"] == "structure"}
    check(R, "hooke_cli_artifacts_and_selection", p.returncode == 0 and len(sel) == 1 and disjoint
          and recomputed == sel[0]["rank"] and struct_splits == {"test"}
          and all(c["validation"] is not None for c in cands),
          exit_code=p.returncode, n_candidates=len(cands), selected=sel[0]["infix"],
          split_sizes={k: len(v) for k, v in parts.items()},
          selection_recomputed_from_validation=recomputed == sel[0]["rank"],
          structure_metric_splits=sorted(struct_splits))

    # 2. Report regeneration offline (search disabled) is byte-identical
    before = (out / "report/report.md").read_bytes()
    real_search = genetic.GeneticProgramSearch.search
    genetic.GeneticProgramSearch.search = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("search called"))
    try:
        srdiscovery.generate_report(out, out / "report")
        same = (out / "report/report.md").read_bytes() == before
        err = None
    except AssertionError as exc:
        same, err = False, str(exc)
    finally:
        genetic.GeneticProgramSearch.search = real_search
    check(R, "report_regenerates_without_search", same, error=err)

    # 3. Split isolation: capture what the engine receives
    captured = {}

    def spy(self, problem, budget=None, *, seed=0, evaluator=None):
        captured["problem"] = problem
        return real_search(self, problem, budget, seed=seed, evaluator=evaluator)

    genetic.GeneticProgramSearch.search = spy
    try:
        gen = load_problem("algebraic/hooke").generate(seed=3, noise=0.01)
        res = srdiscovery.fit_observations(gen.observations, target="force", seed=3,
                                           budget={"max_generations": 8, "population_size": 60},
                                           reference="-(k*x)")
    finally:
        genetic.GeneticProgramSearch.search = real_search
    prob = captured["problem"]
    obs = gen.observations
    test_mask = res.split.mask(obs, "test")
    test_y = set(np.round(obs.columns["force"][test_mask], 12).tolist())
    train_y = set(np.round(prob.y_train, 12).tolist())
    val_y = set(np.round(prob.y_validation, 12).tolist())
    fields = set(vars(prob))
    check(R, "search_problem_excludes_test_and_reference",
          not (test_y & train_y) and not (test_y & val_y)
          and not any("reference" in f for f in fields) and prob.answer_disclosed is False,
          search_problem_fields=sorted(fields), n_train=len(prob.y_train),
          n_validation=len(prob.y_validation), n_test=int(test_mask.sum()))

    # 4. In-search scoring changes the outcome and is recorded as such
    class Reversed:
        def score(self, eq, ctx):
            b = ErrorComplexityObjective().score(eq, ctx)
            return b if not b.valid else ScoreBreakdown(-b.terms["nmse"], terms={
                "reversed": -b.terms["nmse"], "complexity": b.terms["complexity"]})

    X = {v: obs.columns[v] for v in ("k", "x", "mass")}
    kw = dict(seed=5, budget={"max_generations": 8, "population_size": 60},
              engine_options={"linear_scaling": False, "refine_constants": False})
    normal = srdiscovery.fit(X, obs.columns["force"], **kw)
    rev = srdiscovery.fit(X, obs.columns["force"], evaluator=Reversed(), **kw)
    r2n = 1 - np.mean((normal.predict(X) - obs.columns["force"]) ** 2) / np.var(obs.columns["force"])
    r2r = 1 - np.mean((rev.predict(X) - obs.columns["force"]) ** 2) / np.var(obs.columns["force"])
    modes = (normal.result.candidate_sets["y"].coupling_mode,
             rev.result.candidate_sets["y"].coupling_mode)
    check(R, "in_search_objective_changes_search", r2n > 0.99 and r2r < 0.5
          and modes == ("native_fit", "in_search"),
          r2_default=float(r2n), r2_reversed=float(r2r), coupling_modes=list(modes),
          note="native engine only; no rerank or external_proposal arm exists yet")

    # 5. SHO: grouped split, separate derivative and rollout evidence, provenance
    sho = tmp / "sho"
    p = sh("fit-dynamics", "examples/data/sho.csv", "--states", "x,v", "--time", "t",
           "--group-column", "group_id", "--seed", "11", "--operators", "add,sub,mul",
           "--max-depth", "3", "--generations", "15", "--population", "120", "--output", str(sho),
           "--reference", '{"x": "v", "v": "-4*x"}')
    det = read_json(sho / "details.json")
    man = read_json(sho / "fit_manifest.json")
    m = read_json(sho / "metrics.json")
    sp = det["split"]
    test_groups = set(sp["partitions"]["test"])
    roll_ids = {r["trajectory_id"] for r in det["rollout"]["test"]}
    lineage = man["dataset"]["lineage"]["records"]
    scopes = {(x["scope"], x["split"]) for x in m}
    check(R, "sho_grouped_split_rollout_vs_derivative", p.returncode == 0 and sp["unit"] == "group"
          and not (set(sp["partitions"]["train"]) & test_groups) and roll_ids == test_groups
          and ("derivative_label", "test") in scopes and ("rollout", "test") in scopes
          and lineage["d_x"]["origin"] == "derived"
          and lineage["d_x"]["transform"] == "time_derivative/central2/v1",
          exit_code=p.returncode, test_trajectories=sorted(test_groups),
          rollout_trajectories=sorted(roll_ids), derivative_lineage=lineage["d_x"],
          structure={x["target"]: x["value"] for x in m if x["metric"] == "structure_recovered"},
          rollout_nmse=[x["value"] for x in m if x["metric"] == "rollout_nmse"
                        and x["split"] == "test"])

    # 6. Study: interrupt + resume via CLI keeps completed trials; pairing verified
    run = tmp / "core"
    a = sh("study", "run", "examples/studies/core_smoke.yaml", "--output", str(run),
           "--max-trials", "3")
    markers = {d.name: (d / "COMPLETED.json").read_bytes()
               for d in (run / "trials").iterdir() if (d / "COMPLETED.json").exists()}
    b = sh("study", "resume", str(run))
    kept = all((run / "trials" / k / "COMPLETED.json").read_bytes() == v for k, v in markers.items())
    trials = pq.read_table(run / "trials.parquet").to_pylist()
    check(R, "study_interrupt_resume_cli", a.returncode == 0 and b.returncode == 0 and kept
          and len(markers) == 3 and all(t["status"] == "completed" for t in trials),
          completed_before_resume=len(markers), final_statuses=sorted({t["status"] for t in trials}),
          n_trials=len(trials))

    pair = tmp / "pair.yaml"
    pair.write_text(json.dumps({
        "schema_version": 1, "study_id": "audit-pair", "seeds": [11],
        "matrix": {"problem": ["ode/simple_harmonic_oscillator"], "noise": [0.02],
                   "calibration": ["none", "rollout"]},
        "budget": {"max_generations": 8, "population_size": 60}}))
    prun = tmp / "pair"
    c = sh("study", "run", str(pair), "--output", str(prun))
    ptrials = pq.read_table(prun / "trials.parquet").to_pylist()
    dets = [read_json(prun / t["path"] / "details.json") for t in ptrials]
    fps = {read_json(prun / t["path"] / "fit_manifest.json")["data_fingerprint"] for t in ptrials}
    check(R, "paired_arms_share_data_split", c.returncode == 0 and len(ptrials) == 2
          and dets[0]["split"] == dets[1]["split"] and len(fps) == 1
          and len({t["data_condition_id"] for t in ptrials}) == 1,
          arms=[t["cond_calibration"] for t in ptrials],
          calibration=[d["calibration"].get("status", "none") for d in dets])

    # 7. Eight paper smoke recipes (run where implemented; inspect the artifacts)
    papers = {}
    for d in sorted((ROOT / "benchmarks" / "papers").iterdir()):
        r = subprocess.run([sys.executable, "-m", "srbench.cli", "reproduce", str(d), "--profile",
                            "smoke", "--output", str(tmp / "repro" / d.name)], cwd=ROOT,
                           capture_output=True, text=True)
        st = read_json(tmp / "repro" / d.name / "reproduction_status.json")
        papers[d.name] = {"exit_code": r.returncode, "status": st["status"],
                          "n_missing": len(st["missing_components"]),
                          "missing": st["missing_components"],
                          "optional_missing": sorted(st.get("missing_optional_dependencies", {})),
                          "trial_counts": st.get("trial_counts")}
    check(R, "paper_smoke_recipes_report_status",
          all(v["exit_code"] in (0, 3) for v in papers.values()) and len(papers) == 8,
          papers=papers, n_completed=sum(v["status"] == "completed" for v in papers.values()))

    def trials_of(name):
        run = tmp / "repro" / name / "run"
        rows = pq.read_table(run / "trials.parquet").to_pylist() if run.exists() else []
        return run, rows

    # 8. LLM arm: in-search coupling, offline replay, paired with the no-LLM arm
    run, rows = trials_of("llm_guided_sr")
    if rows:
        llm = next(t for t in rows if t["cond_objective"] == "llm_replay")
        base = next(t for t in rows if t["cond_objective"] == "default")
        det = read_json(run / llm["path"] / "details.json")["objective"]
        cands = read_jsonl(run / llm["path"] / "candidates.jsonl")
        base_c = read_jsonl(run / base["path"] / "candidates.jsonl")
        check(R, "llm_in_search_offline_replay_paired",
              det["stats"]["model_calls"] == 0 and det["stats"]["cache_hits"] > 0
              and det["stats"]["replay_misses"] == 0
              and all(c["coupling_mode"] == "in_search" for c in cands)
              and all(c["coupling_mode"] == "native_fit" for c in base_c)
              and llm["data_condition_id"] == base["data_condition_id"]
              and [c["infix"] for c in cands] != [c["infix"] for c in base_c],
              stats=det["stats"], prompt_id=det["prompt_id"], provider=det["provider"],
              answer_disclosed=det["answer_disclosed"],
              note="scores come from the deterministic HeuristicProvider stand-in, not an LLM")

    # 9. SciMED: one feature per group, gates logged, knowledge arms differ
    run, rows = trials_of("scimed")
    if rows:
        dets = {t["cond_knowledge"]: read_json(run / t["path"] / "details.json") for t in rows}
        on, off = dets["11111"], dets["00000"]
        groups = on["config"]["feature_groups"]
        sel = on["feature_selection"]["selected"]
        check(R, "scimed_feature_groups_gates_knowledge",
              all(sum(f in g for f in sel) == 1 for g in groups)
              and "consensus" in on["gates"] and "quality" in on["gates"]
              and off["feature_selection"].get("enabled") is False
              and on["config"]["loss"] == "mixed_norm" and off["config"]["loss"] == "nmse",
              selected=sel, gates_on=on["gates"], las_vegas_on=on["las_vegas"].get("ran"),
              performance_gap=on["performance_gap"])

    # 10. Output distillation: student targets, scopes, paired direct control
    run, rows = trials_of("boosting_distillation")
    if rows:
        t = rows[0]
        det = read_json(run / t["path"] / "details.json")
        man = read_json(run / t["path"] / "fit_manifest.json")
        met = read_json(run / t["path"] / "metrics.json")
        lin = man["dataset"]["lineage"]["records"]["y__teacher"]
        scopes = {(m["scope"], m["target"]) for m in met if m["split"] == "test"}
        check(R, "output_distillation_targets_and_controls",
              lin["origin"] == "derived" and lin["transform"].startswith("teacher:knn")
              and det["student_target_rows"]["test"].startswith("observed")
              and det["direct_control"]["same_rows_and_budget"]
              and {("teacher_fidelity", "y"), ("observed_label", "y:direct_sr")} <= scopes,
              student_target_rows=det["student_target_rows"], lineage=lin)

    # 11. Activation distillation: frozen layer, per-neuron records
    run, rows = trials_of("hidden_layer_distillation")
    if rows:
        det = read_json(run / rows[0]["path"] / "details.json")
        check(R, "activation_distillation_frozen_layer",
              det["symbolic_layer_frozen_during_head_fit"] is True
              and [n["neuron"] for n in det["neurons"]] == list(range(det["n_neurons"])),
              n_neurons=det["n_neurons"], statuses=[n["status"] for n in det["neurons"]])

    # 12. RIED: availability boundary and training-only reconstruction (smoke: ball drop with
    # Cd hidden; learned arms fitted on training rows, clean-trained under noise; arms paired
    # on one data condition per noise level)
    run, rows = trials_of("ried")
    if rows:
        ok = True
        info = {}
        by_dc: dict = {}
        for t in rows:
            det = read_json(run / t["path"] / "details.json")
            av = det["availability"]
            arm = f"{t['cond_observation']}/{t['cond_reconstruction']}/noise{t.get('cond_noise')}"
            info[arm] = av["search_variables"]
            by_dc.setdefault(t["data_condition_id"], set()).add(
                (t["cond_observation"], t["cond_reconstruction"]))
            if t["cond_observation"] != "full":
                ok &= "Cd" not in av["search_variables"] and av["hidden_from_search"] == ["Cd"]
            if t["cond_reconstruction"] not in ("none", "full"):
                ok &= det["reconstruction"]["fitted_on"].startswith("train")
        arms = list(by_dc.values())
        check(R, "ried_mask_boundary_and_reconstruction", ok and len(arms) >= 1
              and all(a == arms[0] for a in arms), search_variables=info)

    # 13. Closure fixture: event classes
    from srdiscovery.dynamics.events import process_trajectory
    from srdiscovery.systems import load_problem

    g = load_problem("ode/particle_interface_synthetic").generate(seed=0, noise=0.01)
    got = {}
    for tr, meta in zip(g.observations.trajectories(["y"]), g.metadata["trajectories"]):
        rec = process_trajectory(tr.t, tr.states["y"], href=0.30, h=0.04)
        got[meta["expected_class"]] = (rec.event_class, rec.retention_time)
    check(R, "closure_fixture_event_classes", all(k == v[0] for k, v in got.items()),
          classified=got)

    # 14. gplearn adapter semantics through the public API (optional extra)
    from srdiscovery.plugins import registry

    if registry.info("gplearn").available:
        res = srdiscovery.fit(X, obs.columns["force"], engine="gplearn", seed=1,
                              budget={"max_generations": 5, "population_size": 200},
                              grammar={"operators": {"add": 1, "sub": 1, "mul": 1, "pdiv": 1}})
        cs = res.result.candidate_sets["y"]
        ops = {o for c in cs.candidates for o in c.expression.operators()}
        check(R, "gplearn_exact_operator_export", "pdiv" not in ops
              and max(cs.trace[0]["export_parity_max_abs"]) < 1e-12,
              operators=sorted(ops), mapping=cs.trace[0]["operator_mapping"])
    else:
        R["gplearn_exact_operator_export"] = {"pass": None, "skipped": registry.info("gplearn").reason}
    # 15. Graph: dual objective scored inside native search, rollouts per candidate
    from srdiscovery.data import make_split as _split
    from srdiscovery.expressions import Grammar as _G
    from srdiscovery.search import SearchBudget as _B
    from srdiscovery.systems.generators import generate as _gen
    from srdiscovery.workflows.direct import SearchSettings as _S
    from srdiscovery.workflows.graph import run_graph

    g = _gen("heat_1d", seed=0, n_runs=4, nx=16, nt=21)
    sp = _split(g.observations, policy="grouped",
                fractions={"train": 0.5, "validation": 0.25, "test": 0.25}, seed=0)
    st = _S(grammar=_G.from_dict({"operators": {"add": 1, "mul": 1}, "max_depth": 3,
                                  "max_size": 7}), budget=_B(max_generations=3,
                                                             population_size=20), seed=1)
    r = run_graph(g.observations, sp, dx=g.metadata["dx"], bc="neumann", representation="dual",
                  encoder_options={"steps": 30}, settings=st)
    check(R, "graph_dual_objective_in_search",
          r.candidate_sets["u"].coupling_mode == "in_search"
          and r.details["simulator_calls"]["train_objective"] > 0
          and r.details["encoder"]["trained_on"] == "train",
          simulator_calls=r.details["simulator_calls"])

    # 16. Diffusion: retained frames bit-identical, origin masks exact, per N
    from srdiscovery.data.fields import fields_2d
    from srdiscovery.enrichment import FrameRetention, enrich

    b = fields_2d(_gen("heat_2d", seed=0, n_runs=2, n=8).observations, ["u"])
    ok = True
    for n in (2, 4, 8, 16):
        sparse = FrameRetention(n, seed=1).apply(b)
        out, _ = enrich(None, sparse, "interpolation")
        ob = sparse.observed
        ok &= bool((ob.sum(1) == n).all() and (out.observed == ob).all()
                   and (out.data[:, 0][ob] == b.data[:, 0][ob]).all())
    check(R, "diffusion_frame_contract", ok)

    # 17. Per-trial timeout recorded with stage and kept in denominators
    with tempfile.TemporaryDirectory() as tmp:
        from srdiscovery.experiments import run_study as _run

        man = _run({"schema_version": 1, "study_id": "to", "seeds": [1],
                    "matrix": {"problem": ["algebraic/hooke"]}, "max_trial_seconds": 0.01,
                    "budget": {"max_generations": 400, "population_size": 400}},
                   output_dir=Path(tmp) / "r")
        check(R, "per_trial_timeout_recorded", man.counts == {"timed_out": 1}
              and man.trials[0]["stage"] in ("materialize", "search"), counts=man.counts)

    # 18. Table to graph (s6): trajectory and tabular modes score in search with the
    # physics terms; subsampled training units never leak into evaluation
    from srdiscovery.data.split import subsample_train

    ev = {}
    ok = True
    for system, kw in (("capacitance", {"n_trajectories": 6, "n_points": 41}),
                       ("hooke", {"n_samples": 150})):
        g = _gen("graph_benchmark", seed=0, system=system, base_parameters=kw)
        md = g.metadata
        sp = _split(g.observations, policy="random_rows" if md["graph_mode"] == "tabular"
                    else "grouped", fractions={"train": 0.5, "validation": 0.25,
                                               "test": 0.25}, seed=0)
        half = subsample_train(sp, 0.5, seed=3)
        st = _S(grammar=_G.from_dict({"operators": {"add": 1, "sub": 1, "mul": 1, "pdiv": 1},
                                      "max_size": 9}),
                budget=_B(max_generations=3, population_size=20), seed=1)
        r = run_graph(g.observations, half, dx=0.0, bc="periodic", representation="dual",
                      mode=md["graph_mode"], target=md["graph_target"],
                      features=md["graph_features"], settings=st,
                      weights={"symm": 0.1, "bc": 0.1, "constants": 0.001},
                      symmetries=[{"kind": "time_shift", "variable": "f3"}],
                      encoder_options={"steps": 20})
        cs = r.candidate_sets[md["graph_target"]]
        terms = set(cs.candidates[0].train.terms)
        names = {m.metric for m in r.metrics}
        need = {"symmetry_violation", "compactness_latent", "silhouette_latent"}
        ok &= (cs.coupling_mode == "in_search" and {"symm", "constants"} <= terms
               and need <= names and set(half.ids("test")) == set(sp.ids("test"))
               and set(half.ids("train")) < set(sp.ids("train")))
        ev[system] = {"coupling": cs.coupling_mode, "terms": sorted(terms),
                      "train_units": len(half.ids("train"))}
    check(R, "graph_general_modes_physics_terms", bool(ok), **ev)

    # 20. Session 7: RIED noise protocol (clean frozen encoder, clean test targets), PhysLDM
    # track completion keeps measured frames and enforces incompressibility, missing public
    # tables are recorded as unavailable trials (never silently skipped)
    from srdiscovery.data.masks import MaskSpec as _MS
    from srdiscovery.systems import load_problem as _lp
    from srdiscovery.workflows.generative_enrichment import run_generative_enrichment_track
    from srdiscovery.workflows.partial_observability import run_partial_observability as _rr

    p = _lp("ried/ball_drop")
    noisy = p.generate(seed=2, noise=0.05, noise_type="both_gaussian", n_trajectories=10,
                       n_points=12)
    clean = p.generate(seed=2, n_trajectories=10, n_points=12)
    sp = _split(noisy.observations, policy="grouped", fractions=p.split["fractions"], seed=0)
    st = _S(grammar=_G.from_dict(p.grammar), budget=_B(max_generations=2, population_size=20),
            seed=1)
    rr = _rr(noisy.observations, sp, target="a", mask=_MS("Cd", ("Cd",)), reconstruction="ukf",
             reconstruction_options={"model": "ried_ball_drop"}, settings=st,
             clean_observations=clean.observations)
    pn = _lp("diffusion/navier_stokes")
    gn = pn.generate(seed=0, n_runs=12, n=16, nt=8)
    spn = _split(gn.observations, policy="grouped", fractions=pn.split["fractions"], seed=0)
    rd = run_generative_enrichment_track(gn.observations, spn, track="navier_stokes", dx=gn.metadata["dx"],
                             n_frames=3, arm="generative_physics", settings=_S(grammar=_G.from_dict(
                                 pn.grammar), budget=_B(max_generations=2, population_size=20)),
                             pipeline_options={"steps": 40, "n_components": 6, "hidden": 16,
                                               "n_triples": 200}, max_rows_per_part=200)
    md = {(m.metric, m.split): m.value for m in rd.metrics}
    import os as _os

    from srdiscovery.experiments.planner import plan_study as _plan
    from srdiscovery.experiments.spec import load_study as _ls

    old = _os.environ.get("SRDISCOVERY_DATA_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        _os.environ["SRDISCOVERY_DATA_DIR"] = tmp
        tr = _plan(_ls({"schema_version": 1, "study_id": "d", "seeds": [1],
                        "matrix": {"problem": ["tabular/1027_esl"]}})).trials[0]
    if old is None:
        _os.environ.pop("SRDISCOVERY_DATA_DIR", None)
    else:
        _os.environ["SRDISCOVERY_DATA_DIR"] = old
    check(R, "noise_protocol_enrichment_tracks_public_data",
          rr.details["noise_protocol"]["encoder_trained_on"] == "clean"
          and md.get(("measured_frames_preserved", "validation")) == 1.0
          and md.get(("divergence_relative", "validation"), 1.0) < 1e-8
          and tr.planned_status == "unavailable" and "fetch" in tr.reason,
          divergence=md.get(("divergence_relative", "validation")), data_trial=tr.reason)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(R, indent=2, sort_keys=True, default=str)
    text = text.replace(str(tmp), "<tmp>").replace(str(ROOT), "<repo>")   # no machine paths
    Path(args.out).write_text(text + "\n")
    return 0 if all(v["pass"] is not False for v in R.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
