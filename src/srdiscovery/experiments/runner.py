"""Local study execution with atomic per-trial artifacts and verified resume.

Run directory layout::

    manifest.json            run-level manifest (status, fingerprints, counts)
    resolved_study.yaml      study with profile merged
    plan.json                trials, conditions and seed plans
    data_conditions.json     shared data draws (paired arms reuse them)
    splits.parquet           split membership per data condition (written
                             before any trial executes)
    trials/<id>/attempt-NNN/ per-attempt artifacts
    trials/<id>/COMPLETED.json  published only after artifacts are final
    trials.parquet, metrics.parquet, candidates.jsonl   consolidated outputs
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..data.schema import ObservationSet
from ..data.split import SplitPlan, make_split, subsample_train
from ..expressions.operators import Grammar
from ..search.protocol import SearchBudget
from ..search.selection import SelectionPolicy
from ..workflows.direct import SearchSettings, run_direct
from ..workflows.dynamics import run_dynamics
from .artifacts import load_discovery, verify_artifacts, write_discovery_artifacts
from .dispatch import build_objective, finalize_objective, run_workflow
from .planner import DataCondition, Trial, TrialPlan, plan_study, resolve_workflow
from .spec import StudySpec, load_study
from .store import (
    RUN_SCHEMA_VERSION,
    code_fingerprint,
    dependency_fingerprint,
    environment_record,
    now_iso,
    read_json,
    read_parquet,
    read_yaml,
    write_json,
    write_jsonl,
    write_parquet,
    write_yaml,
)

TRIAL_STATUSES = ("completed", "failed", "timed_out", "unavailable", "incomplete", "planned")


class RunExistsError(FileExistsError):
    pass


def _dynamics_form(problem, gen) -> dict:
    form = gen.metadata.get("model_form") or problem.model_form
    if form in ("discrete_map", "delay"):
        return {"model_form": form, "tau": gen.metadata.get("tau")}
    return {}


class FingerprintMismatch(RuntimeError):
    pass


@dataclass
class RunManifest:
    path: Path
    data: dict[str, Any]
    trials: list[dict] = field(default_factory=list)

    @property
    def status(self) -> str:
        return self.data.get("status", "unknown")

    @property
    def counts(self) -> dict[str, int]:
        return self.data.get("trial_counts", {})

    def metrics(self) -> list[dict]:
        p = self.path / "metrics.parquet"
        return read_parquet(p) if p.is_file() else []


def _mp_context():
    import multiprocessing as mp
    import sys

    # forkserver avoids forking a multi-threaded parent (BLAS, pyarrow); it needs an
    # importable __main__, so interactive sessions, notebooks and `python -` use fork
    methods = mp.get_all_start_methods()
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if "forkserver" in methods and main_file and not main_file.startswith("<"):
        return mp.get_context("forkserver")
    return mp.get_context("fork" if "fork" in methods else "spawn")


class StudyRunner:
    """Executes trials sequentially in-process, or in child processes when ``jobs > 1``
    or the study sets ``max_trial_seconds`` (a child past its limit is terminated and the
    trial recorded as ``timed_out`` with the stage it had reached)."""

    def __init__(self, *, verbose: bool = False, jobs: int = 1) -> None:
        self.verbose = verbose
        self.jobs = max(1, int(jobs))

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    # ------------------------------------------------------------- planning
    def plan(self, spec: StudySpec) -> TrialPlan:
        return plan_study(spec)

    # ------------------------------------------------------------ execution
    def run(self, spec: StudySpec, output_dir: str | Path, *, max_trials: int | None = None
            ) -> RunManifest:
        out = Path(output_dir)
        if (out / "manifest.json").exists():
            raise RunExistsError(f"{out} already contains a run; use 'study resume {out}'")
        plan = self.plan(spec)
        out.mkdir(parents=True, exist_ok=True)
        write_yaml(out / "resolved_study.yaml", spec.resolved())
        write_json(out / "plan.json", {
            "schema_version": RUN_SCHEMA_VERSION, "study_id": spec.study_id,
            "profile": spec.profile, "source_fingerprints": plan.source_fingerprints,
            "trials": [t.to_dict() for t in plan.trials],
        })
        # Shared draws: data fingerprints and split membership, before execution.
        split_rows, dc_records = [], {}
        for dcid, dc in plan.data_conditions.items():
            obs, split, _ = self._materialize(plan, dc)
            dc_records[dcid] = {**dc.to_dict(), "data_fingerprint": obs.fingerprint(),
                                "split": split.to_dict()}
            split_rows += [{"data_condition_id": dcid, **r} for r in split.records()]
        write_json(out / "data_conditions.json", dc_records)
        write_parquet(out / "splits.parquet", split_rows,
                      ["data_condition_id", "unit", "unit_id", "partition"])
        manifest = {
            "schema_version": RUN_SCHEMA_VERSION,
            "kind": "study",
            "study_id": spec.study_id,
            "profile": spec.profile,
            "created": now_iso(),
            "source_spec": spec.source_path,
            "environment": environment_record(),
            "fingerprints": {"code": code_fingerprint(), "dependencies": dependency_fingerprint(),
                             "sources": plan.source_fingerprints},
            "status": "running",
            "history": [{"event": "run", "at": now_iso()}],
        }
        write_json(out / "manifest.json", manifest)
        return self._execute_all(out, plan, max_trials=max_trials)

    def resume(self, run_dir: str | Path, *, retry_failed: bool = False, force: bool = False,
               max_trials: int | None = None) -> RunManifest:
        out = Path(run_dir)
        if not (out / "manifest.json").is_file():
            raise FileNotFoundError(f"{out} is not a study run directory")
        manifest = read_json(out / "manifest.json")
        fp = manifest.get("fingerprints", {})
        current = {"code": code_fingerprint(), "dependencies": dependency_fingerprint()}
        changed = [k for k in ("code", "dependencies") if fp.get(k) != current[k]]
        if changed and not force:
            raise FingerprintMismatch(
                f"{', '.join(changed)} fingerprint changed since the run started; completed "
                "trials would mix code versions. Re-run with --force to accept and record this.")
        spec = load_study(read_yaml(out / "resolved_study.yaml") | {"profiles": {}},
                          profile=manifest.get("profile"))
        if manifest.get("source_spec"):
            spec = replace(spec, source_path=manifest["source_spec"])
        plan = self.plan(spec)
        stored = {t["trial_id"]: t for t in read_json(out / "plan.json")["trials"]}
        if [t.trial_id for t in plan.trials] != list(stored):
            raise FingerprintMismatch("re-planned trials differ from plan.json (inputs changed)")
        manifest.setdefault("history", []).append(
            {"event": "resume", "at": now_iso(), "retry_failed": retry_failed,
             "forced_fingerprint_change": changed if force else []})
        manifest["status"] = "running"
        write_json(out / "manifest.json", manifest)
        return self._execute_all(out, plan, retry_failed=retry_failed, max_trials=max_trials)

    # ------------------------------------------------------------- internals
    def _materialize(self, plan: TrialPlan, dc: DataCondition
                     ) -> tuple[ObservationSet, SplitPlan, Any]:
        p = plan.problems[dc.problem]
        gen = p.generate(seed=dc.seeds["data"], noise=dc.noise, noise_type=dc.noise_type,
                         **dc.overrides)
        split = make_split(gen.observations, policy=dc.split_policy, fractions=dc.split_fractions,
                           seed=dc.seeds["split"])
        return gen.observations, split, gen

    def _trial_dir(self, out: Path, trial: Trial) -> Path:
        return out / "trials" / trial.trial_id

    def trial_state(self, out: Path, trial: Trial) -> tuple[str, dict | None]:
        """Return (status, marker). Completion requires a marker whose
        artifact hashes verify; otherwise the trial is ``incomplete``."""
        marker_path = self._trial_dir(out, trial) / "COMPLETED.json"
        if not marker_path.is_file():
            has_attempts = any(self._trial_dir(out, trial).glob("attempt-*"))
            return ("incomplete" if has_attempts else "planned"), None
        marker = read_json(marker_path)
        if marker["status"] == "completed":
            adir = self._trial_dir(out, trial) / marker["attempt_dir"]
            if verify_artifacts(adir, marker.get("artifacts")):
                return "incomplete", marker
        return marker["status"], marker

    def _execute_all(self, out: Path, plan: TrialPlan, *, retry_failed: bool = False,
                     max_trials: int | None = None) -> RunManifest:
        dcs = read_json(out / "data_conditions.json")
        todo = []
        interrupted = False
        for trial in plan.trials:
            if trial.planned_status == "unavailable":
                continue
            status, _ = self.trial_state(out, trial)
            if status == "completed" or (status in ("failed", "timed_out") and not retry_failed):
                self._log(f"skip {trial.trial_id} ({status})")
                continue
            if max_trials is not None and len(todo) >= max_trials:
                interrupted = True
                break
            todo.append(trial)
        limit = plan.spec.max_trial_seconds
        if self.jobs == 1 and limit is None:
            for trial in todo:
                self._execute(out, plan, trial, dcs[trial.data_condition_id])
        else:
            self._execute_isolated(out, plan, todo, dcs, limit)
        return self.consolidate(out, plan, final_status="partial" if interrupted else None)

    def _next_attempt(self, out: Path, trial: Trial) -> int:
        return len(list(self._trial_dir(out, trial).glob("attempt-*"))) + 1

    def _execute_isolated(self, out: Path, plan: TrialPlan, todo: list[Trial], dcs: dict,
                          limit: float | None) -> None:
        import time as _time

        ctx = _mp_context()
        pending = list(todo)
        running: dict = {}  # trial_id -> (process, trial, attempt, started)
        while pending or running:
            while pending and len(running) < self.jobs:
                trial = pending.pop(0)
                n = self._next_attempt(out, trial)
                proc = ctx.Process(target=self._execute,
                                   args=(out, plan, trial, dcs[trial.data_condition_id]),
                                   kwargs={"attempt": n}, daemon=False)
                proc.start()
                running[trial.trial_id] = (proc, trial, n, _time.monotonic())
            _time.sleep(0.02)
            for tid, (proc, trial, n, t0) in list(running.items()):
                if not proc.is_alive():
                    proc.join()
                    if not (self._trial_dir(out, trial) / "COMPLETED.json").is_file() or \
                            read_json(self._trial_dir(out, trial) / "COMPLETED.json").get(
                                "attempt") != n:
                        self._crashed(out, trial, n, f"worker exited with code {proc.exitcode}")
                    del running[tid]
                elif limit is not None and _time.monotonic() - t0 > limit:
                    proc.terminate()
                    proc.join(5)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
                    self._timed_out(out, trial, n, limit)
                    del running[tid]

    def _stage_of(self, adir: Path) -> str:
        f = adir / "stage.txt"
        return f.read_text().strip() if f.is_file() else "materialize"

    def _timed_out(self, out: Path, trial: Trial, n: int, limit: float) -> None:
        tdir = self._trial_dir(out, trial)
        adir = tdir / f"attempt-{n:03d}"
        adir.mkdir(parents=True, exist_ok=True)
        stage = self._stage_of(adir)
        reason = f"exceeded max_trial_seconds={limit:g} during stage {stage!r}"
        write_json(adir / "error.json", {"stage": stage, "error": "TimeoutError: " + reason})
        self._log(f"timeout {trial.trial_id}: {reason}")
        write_json(tdir / "COMPLETED.json", {
            "status": "timed_out", "attempt": n, "attempt_dir": adir.name, "artifacts": {},
            "finished": now_iso(), "code": code_fingerprint(), "stage": stage, "reason": reason})

    def _crashed(self, out: Path, trial: Trial, n: int, reason: str) -> None:
        tdir = self._trial_dir(out, trial)
        adir = tdir / f"attempt-{n:03d}"
        adir.mkdir(parents=True, exist_ok=True)
        stage = self._stage_of(adir)
        write_json(tdir / "COMPLETED.json", {
            "status": "failed", "attempt": n, "attempt_dir": adir.name, "artifacts": {},
            "finished": now_iso(), "code": code_fingerprint(), "stage": stage, "reason": reason})

    def _execute(self, out: Path, plan: TrialPlan, trial: Trial, dc_record: dict, *,
                 attempt: int | None = None) -> None:
        from .. import progress

        n = attempt or self._next_attempt(out, trial)
        adir = self._trial_dir(out, trial) / f"attempt-{n:03d}"
        with progress.log_to(adir / "events.jsonl", trial_id=trial.trial_id):
            self._execute_attempt(out, plan, trial, dc_record, n)

    def _execute_attempt(self, out: Path, plan: TrialPlan, trial: Trial, dc_record: dict,
                         n: int) -> None:
        from .. import progress

        tdir = self._trial_dir(out, trial)
        adir = tdir / f"attempt-{n:03d}"
        adir.mkdir(parents=True, exist_ok=True)
        if (adir / "attempt.json").exists():
            raise RuntimeError(f"{adir} already holds an attempt")
        spec = plan.spec
        write_json(adir / "attempt.json", {"trial": trial.to_dict(), "attempt": n,
                                            "started": now_iso(), "status": "running"})
        self._log(f"run  {trial.trial_id} attempt {n}: {trial.condition} seed={trial.seed}")
        stage = "materialize"

        def mark(st: str) -> str:
            (adir / "stage.txt").write_text(st)
            progress.emit("stage", stage=st)
            return st

        mark(stage)
        try:
            dc = DataCondition(**{k: v for k, v in dc_record.items()
                                  if k in DataCondition.__dataclass_fields__})
            obs, _, gen = self._materialize(plan, dc)
            if obs.fingerprint() != dc_record["data_fingerprint"]:
                raise RuntimeError("regenerated data does not match the stored fingerprint")
            split = SplitPlan.from_dict(dc_record["split"])  # shared, stored draw
            if "train_fraction" in trial.condition:
                split = subsample_train(split, float(trial.condition["train_fraction"]),
                                        seed=dc_record["seeds"]["split"])
            problem = plan.problems[trial.condition["problem"]]
            eng = trial.condition["engine"]
            grammar = Grammar.from_dict({**problem.grammar, **spec.grammar})
            sel = dict(spec.selection)
            if "selection_policy" in trial.condition:
                sel["policy"] = trial.condition["selection_policy"]
            eopts = dict(spec.engine_options.get(eng, {}))
            ebudget = eopts.pop("budget", None) or {}  # per-engine budget override
            settings = SearchSettings(
                engine=eng, engine_options=eopts, grammar=grammar,
                budget=SearchBudget.from_dict({**spec.budget, **ebudget}),
                selection=SelectionPolicy.from_dict(sel), seed=trial.seeds["search"])
            stage = mark("search")
            workflow = resolve_workflow(spec, trial.condition, problem)
            if workflow == "direct":
                evaluator, llm_info = build_objective(spec, trial, problem, gen, out)
                result = run_direct(obs, split, target=problem.target, settings=settings,
                                    reference=gen.reference.get(problem.target),
                                    reference_source=gen.reference_source,
                                    structure_rtol=problem.structure_rtol, evaluator=evaluator,
                                    answer_disclosed=bool(llm_info.get("answer_disclosed")))
                if llm_info:
                    finalize_objective(result, evaluator, llm_info)
            elif workflow != "dynamics":
                result = run_workflow(workflow, spec, trial, problem, obs, split, gen, settings)
            else:
                result = run_dynamics(
                    obs, split, states=list(problem.states), settings=settings,
                    include_time=spec.include_time,
                    derivative_method=problem.derivatives.get("method", "central2"),
                    calibration=trial.condition.get("calibration", spec.calibration),
                    solver=problem.solver, reference=gen.reference,
                    reference_source=gen.reference_source, structure_rtol=problem.structure_rtol,
                    **_dynamics_form(problem, gen))
            stage = mark("persist")
            hashes = write_discovery_artifacts(adir, result, manifest={
                "trial_id": trial.trial_id, "condition": trial.condition, "seeds": trial.seeds,
                "data_condition_id": trial.data_condition_id, "attempt": n})
            marker = {"status": "completed", "attempt": n, "attempt_dir": adir.name,
                      "artifacts": hashes, "finished": now_iso(), "code": code_fingerprint(),
                      "stage": "done", "reason": None}
        except Exception as exc:  # trial-level failure stays visible
            write_json(adir / "error.json", {"stage": stage, "error": f"{type(exc).__name__}: {exc}",
                                              "traceback": traceback.format_exc()})
            marker = {"status": "failed", "attempt": n, "attempt_dir": adir.name, "artifacts": {},
                      "finished": now_iso(), "code": code_fingerprint(), "stage": stage,
                      "reason": f"{type(exc).__name__}: {exc}"}
        progress.emit("status", status=marker["status"], reason=marker["reason"])
        write_json(tdir / "COMPLETED.json", marker)  # published last

    def consolidate(self, out: Path, plan: TrialPlan | None = None,
                    final_status: str | None = None) -> RunManifest:
        """Rebuild trials.parquet / metrics.parquet / candidates.jsonl from trial dirs."""
        out = Path(out)
        trials_raw = read_json(out / "plan.json")["trials"]
        rows, metric_rows, cand_rows = [], [], []
        for td in trials_raw:
            t = Trial.from_dict(td)
            cond = {f"cond_{k}": (v if isinstance(v, str) else repr(v)) for k, v in t.condition.items()}
            base = {"trial_id": t.trial_id, "index": t.index, "seed": t.seed,
                    "data_condition_id": t.data_condition_id, "required": t.required, **cond}
            if t.planned_status == "unavailable":
                rows.append({**base, "status": "unavailable", "attempt": None, "stage": "plan",
                             "reason": t.reason, "equation": None, "complexity": None,
                             "path": None})
                continue
            status, marker = self.trial_state(out, t)
            row = {**base, "status": status, "attempt": marker.get("attempt") if marker else None,
                   "stage": marker.get("stage") if marker else None,
                   "reason": marker.get("reason") if marker else None, "equation": None,
                   "complexity": None, "path": None}
            if status == "completed" and marker:
                adir = out / "trials" / t.trial_id / marker["attempt_dir"]
                art = load_discovery(adir)
                row.update({"equation": str(art["model"]), "complexity": art["model"].complexity(),
                            "path": str(adir.relative_to(out)),
                            "runtime_seconds": art["manifest"].get("runtime_seconds")})
                for m in art["metrics"]:
                    metric_rows.append({"trial_id": t.trial_id, "seed": t.seed, **cond, **m})
                for c in art["candidates"]:
                    cand_rows.append({"trial_id": t.trial_id, **c})
            rows.append(row)
        write_parquet(out / "trials.parquet", rows)
        write_parquet(out / "metrics.parquet", metric_rows)
        write_jsonl(out / "candidates.jsonl", cand_rows)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        manifest = read_json(out / "manifest.json")
        required_open = [r for r in rows if r["required"] and r["status"] in ("planned", "incomplete")]
        if final_status:
            status = final_status
        elif required_open:
            status = "partial"
        elif counts.get("failed") or counts.get("timed_out"):
            status = "completed_with_failures"
        else:
            status = "completed"
        manifest.update({"status": status, "trial_counts": counts, "updated": now_iso(),
                         "n_trials": len(rows)})
        write_json(out / "manifest.json", manifest)
        return RunManifest(out, manifest, rows)


def run_study(spec: StudySpec | str | Path | dict, *, output_dir: str | Path,
              profile: str | None = None, max_trials: int | None = None,
              verbose: bool = False, jobs: int = 1) -> RunManifest:
    if not isinstance(spec, StudySpec):
        spec = load_study(spec, profile=profile)
    return StudyRunner(verbose=verbose, jobs=jobs).run(spec, output_dir, max_trials=max_trials)


def resume_study(run_dir: str | Path, *, retry_failed: bool = False, force: bool = False,
                 max_trials: int | None = None, verbose: bool = False,
                 jobs: int = 1) -> RunManifest:
    return StudyRunner(verbose=verbose, jobs=jobs).resume(run_dir, retry_failed=retry_failed, force=force,
                                               max_trials=max_trials)


def load_run(path: str | Path) -> RunManifest:
    p = Path(path)
    if (p / "manifest.json").is_file():
        m = read_json(p / "manifest.json")
        rows = read_parquet(p / "trials.parquet") if (p / "trials.parquet").is_file() else []
        return RunManifest(p, m, rows)
    if (p / "fit_manifest.json").is_file():
        return RunManifest(p, read_json(p / "fit_manifest.json"), [])
    raise FileNotFoundError(f"{p} is not a run directory")
