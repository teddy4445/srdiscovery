"""Study runner: validation, planning, artifact persistence, resume, reports."""

import json

import pytest
from conftest import write_study

from srdiscovery.experiments import (
    StudyValidationError,
    generate_report,
    load_run,
    load_study,
    plan_study,
    resume_study,
    run_study,
)
from srdiscovery.experiments.runner import FingerprintMismatch, RunExistsError
from srdiscovery.experiments.store import read_json, read_parquet


@pytest.mark.parametrize("override,msg", [
    ({"max_trial_seconds": -1}, "max_trial_seconds"),
    ({"problem_overrides": {"n_runs": 3}}, "problem_overrides"),
    ({"matrix": {"problem": ["algebraic/hooke"], "colour": ["red"]}}, "unknown matrix axis"),
    ({"selection": {"partition": "test"}}, "never the outer test"),
    ({"seeds": []}, "seeds"),
    ({"split": {"policy": "random_rows", "fractions": {"train": 0.8, "validation": 0.2}}},
     "outer test"),
    ({"exclude": [{"noise": 0.5}]}, "not in matrix"),
    ({"budget": {"generations": 3, "bogus": 1}}, "budget"),
])
def test_validation_errors(tmp_path, override, msg):
    with pytest.raises(StudyValidationError, match=msg):
        load_study(write_study(tmp_path / "s.yaml", **override))


def test_planning_errors(tmp_path):
    spec = load_study(write_study(tmp_path / "s0.yaml", matrix={
        "problem": ["algebraic/hooke"], "representation": ["dual"]}))
    with pytest.raises(StudyValidationError, match="applies only to workflows"):
        plan_study(spec)
    spec = load_study(write_study(tmp_path / "s.yaml", split="grouped"))
    with pytest.raises(StudyValidationError, match="grouped"):
        plan_study(spec)
    spec = load_study(write_study(tmp_path / "s2.yaml", matrix={"problem": ["algebraic/nope"]}))
    with pytest.raises(StudyValidationError, match="not found"):
        plan_study(spec)
    spec = load_study(write_study(tmp_path / "s3.yaml", matrix={
        "problem": ["algebraic/hooke"], "reconstruction": ["none"]}))
    with pytest.raises(StudyValidationError, match="applies only"):
        plan_study(spec)


def test_core_smoke_validates(repo):
    plan = plan_study(load_study(repo / "examples/studies/core_smoke.yaml"))
    assert len(plan.trials) == 8 and len(plan.data_conditions) == 8
    again = plan_study(load_study(repo / "examples/studies/core_smoke.yaml"))
    assert [t.trial_id for t in plan.trials] == [t.trial_id for t in again.trials]


def test_paired_arms_share_data_and_split(tmp_path):
    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11],
                                  matrix={"problem": ["algebraic/hooke"], "noise": [0.02],
                                          "selection_policy": ["pareto_error_complexity",
                                                               "best_validation"]}))
    plan = plan_study(spec)
    assert len(plan.trials) == 2 and len(plan.data_conditions) == 1
    a, b = plan.trials
    assert a.data_condition_id == b.data_condition_id and a.trial_id != b.trial_id
    m = run_study(spec, output_dir=tmp_path / "run")
    assert m.status == "completed"
    paths = [r["path"] for r in m.trials]
    splits = [read_json(tmp_path / "run" / p / "details.json")["split"] for p in paths]
    assert splits[0] == splits[1]
    fps = {read_json(tmp_path / "run" / p / "fit_manifest.json")["data_fingerprint"] for p in paths}
    assert len(fps) == 1
    stored = read_parquet(tmp_path / "run/splits.parquet")
    assert {r["data_condition_id"] for r in stored} == {a.data_condition_id}


def test_optional_unavailable_engine_is_recorded(tmp_path, monkeypatch):
    from srdiscovery import plugins

    real = plugins.registry.info

    def fake_info(name, group="srdiscovery.engines"):
        if name == "sindy":
            return plugins.ComponentInfo(group, name, "x", False, "ImportError: no pysindy")
        return real(name, group)

    monkeypatch.setattr(plugins.registry, "info", fake_info)
    path = write_study(tmp_path / "s.yaml", seeds=[11],
                       matrix={"problem": ["algebraic/hooke"], "engine": ["native_gp", "sindy"]})
    with pytest.raises(StudyValidationError, match="optional.engine"):
        plan_study(load_study(path))
    path = write_study(tmp_path / "s2.yaml", seeds=[11],
                       matrix={"problem": ["algebraic/hooke"], "engine": ["native_gp", "sindy"]},
                       optional={"engine": ["sindy"]})
    m = run_study(load_study(path), output_dir=tmp_path / "run")
    st = {r["cond_engine"]: r["status"] for r in m.trials}
    assert st == {"native_gp": "completed", "sindy": "unavailable"}
    assert m.status == "completed"


def test_interrupt_and_resume_preserves_completed(tmp_path, repo):
    spec = load_study(write_study(tmp_path / "s.yaml"))
    out = tmp_path / "run"
    m = run_study(spec, output_dir=out, max_trials=2)
    assert m.status == "partial" and m.counts == {"completed": 2, "planned": 2}
    done = {r["trial_id"]: (out / "trials" / r["trial_id"] / "COMPLETED.json").read_bytes()
            for r in m.trials if r["status"] == "completed"}
    first_metrics = {r["trial_id"]: r for r in m.trials if r["status"] == "completed"}
    with pytest.raises(RunExistsError):
        run_study(spec, output_dir=out)
    m2 = resume_study(out)
    assert m2.status == "completed" and m2.counts == {"completed": 4}
    for tid, blob in done.items():
        assert (out / "trials" / tid / "COMPLETED.json").read_bytes() == blob
        assert not (out / "trials" / tid / "attempt-002").exists()
        row = next(r for r in m2.trials if r["trial_id"] == tid)
        assert row["equation"] == first_metrics[tid]["equation"]
    hist = read_json(out / "manifest.json")["history"]
    assert [h["event"] for h in hist] == ["run", "resume"]


def test_crash_mid_trial_then_resume(tmp_path, monkeypatch):
    import srdiscovery.experiments.runner as runner_mod

    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11]))
    out = tmp_path / "run"
    real = runner_mod.run_direct
    calls = {"n": 0}

    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # simulated kill during the second trial
        return real(*a, **k)

    monkeypatch.setattr(runner_mod, "run_direct", crashing)
    with pytest.raises(KeyboardInterrupt):
        run_study(spec, output_dir=out)
    monkeypatch.setattr(runner_mod, "run_direct", real)
    trials = read_json(out / "plan.json")["trials"]
    t0, t1 = trials[0]["trial_id"], trials[1]["trial_id"]
    assert (out / "trials" / t0 / "COMPLETED.json").is_file()
    assert (out / "trials" / t1 / "attempt-001").is_dir()
    assert not (out / "trials" / t1 / "COMPLETED.json").exists()
    blob = (out / "trials" / t0 / "COMPLETED.json").read_bytes()
    m = resume_study(out)
    assert m.counts == {"completed": 2}
    assert (out / "trials" / t0 / "COMPLETED.json").read_bytes() == blob
    marker = read_json(out / "trials" / t1 / "COMPLETED.json")
    assert marker["attempt"] == 2 and marker["attempt_dir"] == "attempt-002"


def test_failed_trials_stay_visible_and_can_be_retried(tmp_path, monkeypatch):
    import srdiscovery.experiments.runner as runner_mod

    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11]))
    out = tmp_path / "run"
    real = runner_mod.run_direct

    def failing(obs, split, **kw):
        if kw["settings"].seed and obs.version.endswith("noise0.02"):
            raise FloatingPointError("injected numerical failure")
        return real(obs, split, **kw)

    monkeypatch.setattr(runner_mod, "run_direct", failing)
    m = run_study(spec, output_dir=out)
    assert m.status == "completed_with_failures"
    failed = [r for r in m.trials if r["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["stage"] == "search"
    assert "injected" in failed[0]["reason"]
    report = generate_report(out).read_text()
    assert "failed=1" in report
    summary = (out / "report/summary.csv").read_text()
    assert ",0/1," in summary  # failure counted in the recovery denominator
    m2 = resume_study(out)  # failed trials are not retried by default
    assert m2.counts == {"completed": 1, "failed": 1}
    monkeypatch.setattr(runner_mod, "run_direct", real)
    m3 = resume_study(out, retry_failed=True)
    assert m3.counts == {"completed": 2}
    tid = failed[0]["trial_id"]
    assert read_json(out / "trials" / tid / "COMPLETED.json")["attempt"] == 2


def test_tampered_artifacts_are_not_trusted(tmp_path):
    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11], matrix={
        "problem": ["algebraic/hooke"]}))
    out = tmp_path / "run"
    m = run_study(spec, output_dir=out)
    tid = m.trials[0]["trial_id"]
    f = out / "trials" / tid / "attempt-001" / "selected_equation.json"
    f.write_text(f.read_text().replace("force", "forc3"))
    assert load_run(out).trials[0]["status"] == "completed"  # consolidated before tamper
    m2 = resume_study(out)
    assert m2.counts == {"completed": 1}
    assert read_json(out / "trials" / tid / "COMPLETED.json")["attempt"] == 2


def test_fingerprint_change_requires_force(tmp_path):
    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11], matrix={
        "problem": ["algebraic/hooke"]}))
    out = tmp_path / "run"
    run_study(spec, output_dir=out, max_trials=0)
    man = read_json(out / "manifest.json")
    man["fingerprints"]["code"] = "0000"
    (out / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(FingerprintMismatch):
        resume_study(out)
    m = resume_study(out, force=True)
    assert m.status == "completed"
    assert read_json(out / "manifest.json")["history"][-1]["forced_fingerprint_change"] == ["code"]


def test_report_regenerates_without_search(tmp_path, monkeypatch):
    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11], matrix={
        "problem": ["algebraic/hooke", "ode/simple_harmonic_oscillator"], "noise": [0.0]}))
    out = tmp_path / "run"
    run_study(spec, output_dir=out)
    first = generate_report(out, tmp_path / "r1").read_bytes()
    from srdiscovery.search.native import genetic

    def no_search(*a, **k):
        raise AssertionError("search must not run during reporting")

    monkeypatch.setattr(genetic.GeneticProgramSearch, "search", no_search)
    second = generate_report(out, tmp_path / "r2").read_bytes()
    assert first == second
    assert (tmp_path / "r2/summary.csv").read_text() == (tmp_path / "r1/summary.csv").read_text()
    # fit-level report from a trial attempt directory also works offline
    tid = read_json(out / "plan.json")["trials"][1]["trial_id"]
    fit_md = generate_report(out / "trials" / tid / "attempt-001", tmp_path / "r3").read_text()
    assert "Held-out rollouts" in fit_md


def test_run_artifacts_and_manifest_schema(tmp_path, repo):
    jsonschema = pytest.importorskip("jsonschema")
    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[11], matrix={
        "problem": ["algebraic/hooke"]}))
    out = tmp_path / "run"
    run_study(spec, output_dir=out)
    for f in ("manifest.json", "resolved_study.yaml", "plan.json", "splits.parquet",
              "trials.parquet", "candidates.jsonl", "metrics.parquet", "data_conditions.json"):
        assert (out / f).is_file(), f
    schema = json.loads((repo / "schemas/run_manifest.schema.json").read_text())
    jsonschema.validate(read_json(out / "manifest.json"), schema)
    metrics = read_parquet(out / "metrics.parquet")
    keys = {"metric", "scope", "units", "direction", "split", "reference_source", "value",
            "unavailable_reason", "grouping_unit"}
    assert keys <= set(metrics[0])
