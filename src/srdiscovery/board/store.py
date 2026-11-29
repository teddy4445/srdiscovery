"""Read-only view of a log directory: discovers runs and summarises them from disk.

A *study run* is a directory with ``plan.json`` (written before any trial starts); a
*fit run* is a directory with ``fit_manifest.json`` or a live ``events.jsonl``. Trial and
run status are derived from the same files the runner writes (``COMPLETED.json``,
``attempt-*/stage.txt``, ``events.jsonl``), so the board works on finished, partial,
interrupted and still-running runs, and never writes anything.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..progress import read_events

#: a run counts as running if a live attempt changed within this many seconds
LIVE_SECONDS = 120.0
_SKIP_DIRS = {"trials", "report", "__pycache__", ".git", "node_modules"}


def _read_json(p: Path) -> Any:
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


class RunNotFound(KeyError):
    pass


@dataclass
class RunRef:
    run_id: str          # posix path relative to the log directory ("." for the root)
    kind: str            # "study" | "fit"
    path: Path


class LogdirStore:
    """Discovers and summarises runs below ``logdir`` (results cached by file mtimes)."""

    def __init__(self, logdir: str | os.PathLike, *, max_depth: int = 6,
                 live_seconds: float = LIVE_SECONDS) -> None:
        self.logdir = Path(logdir).resolve()
        self.max_depth = max_depth
        self.live_seconds = live_seconds
        self._trial_cache: dict[tuple, dict] = {}

    # ----------------------------------------------------------------- discovery
    def _walk(self, d: Path, depth: int) -> Iterator[RunRef]:
        if (d / "plan.json").is_file():
            yield RunRef(self._rel(d), "study", d)
            return
        if (d / "fit_manifest.json").is_file() or (d / "events.jsonl").is_file():
            yield RunRef(self._rel(d), "fit", d)
            return
        if depth >= self.max_depth:
            return
        try:
            children = sorted(p for p in d.iterdir() if p.is_dir())
        except OSError:
            return
        for c in children:
            if c.name in _SKIP_DIRS or c.name.startswith("."):
                continue
            yield from self._walk(c, depth + 1)

    def _rel(self, d: Path) -> str:
        rel = d.relative_to(self.logdir).as_posix()
        return rel or "."

    def refs(self) -> list[RunRef]:
        return list(self._walk(self.logdir, 0)) if self.logdir.is_dir() else []

    def ref(self, run_id: str) -> RunRef:
        p = (self.logdir / run_id).resolve()
        if p != self.logdir and self.logdir not in p.parents:
            raise RunNotFound(run_id)                       # path traversal
        if (p / "plan.json").is_file():
            return RunRef(self._rel(p), "study", p)
        if (p / "fit_manifest.json").is_file() or (p / "events.jsonl").is_file():
            return RunRef(self._rel(p), "fit", p)
        raise RunNotFound(run_id)

    def signature(self) -> str:
        """Cheap change token for live updates (mtimes of run roots and live attempts)."""
        parts = []
        for r in self.refs():
            parts.append(f"{r.run_id}:{_mtime(r.path)}")
            for f in ("manifest.json", "fit_manifest.json", "events.jsonl"):
                parts.append(str(_mtime(r.path / f)))
            if r.kind == "study":
                tdir = r.path / "trials"
                parts.append(str(_mtime(tdir)))
                for t in (tdir.iterdir() if tdir.is_dir() else []):
                    parts.append(f"{_mtime(t)}")
                    for a in t.glob("attempt-*"):
                        parts.append(f"{_mtime(a / 'events.jsonl')}{_mtime(a / 'stage.txt')}")
        return str(hash("|".join(parts)))

    # ------------------------------------------------------------------- runs
    def list_runs(self) -> list[dict]:
        out = [self.run_summary(r) for r in self.refs()]
        return sorted(out, key=lambda r: r["updated"] or 0, reverse=True)

    def run_summary(self, ref: RunRef) -> dict:
        return self._study_summary(ref) if ref.kind == "study" else self._fit_summary(ref)

    def _study_summary(self, ref: RunRef) -> dict:
        plan = _read_json(ref.path / "plan.json") or {}
        manifest = _read_json(ref.path / "manifest.json") or {}
        trials = self.trials(ref, light=True)
        counts: dict[str, int] = {}
        for t in trials:
            counts[t["status"]] = counts.get(t["status"], 0) + 1
        updated = max([_mtime(ref.path)] + [t.get("updated") or 0 for t in trials])
        if counts.get("running"):
            status = "running"
        elif not manifest:
            status = "interrupted" if trials else "planned"
        else:
            status = manifest.get("status", "unknown")
        axes = sorted({k for t in trials for k in t["condition"]})
        return {"id": ref.run_id, "kind": "study", "name": plan.get("study_id", ref.run_id),
                "profile": plan.get("profile"), "status": status, "counts": counts,
                "n_trials": len(trials), "axes": axes, "updated": updated,
                "created": manifest.get("created")}

    def _fit_summary(self, ref: RunRef) -> dict:
        fm = _read_json(ref.path / "fit_manifest.json")
        events, _ = read_events(ref.path / "events.jsonl")
        last_status = next((e for e in reversed(events) if e.get("kind") == "status"), None)
        updated = max(_mtime(ref.path), _mtime(ref.path / "events.jsonl"))
        if fm is not None:
            status = "completed"
        elif last_status is not None:
            status = last_status.get("status", "unknown")
            if status == "completed":          # search done, artifacts still being saved
                status = "running"
        elif time.time() - updated < self.live_seconds:
            status = "running"
        else:
            status = "interrupted"
        name = ref.path.name if ref.run_id != "." else self.logdir.name
        return {"id": ref.run_id, "kind": "fit", "name": name, "profile": None,
                "status": status, "counts": {status: 1}, "n_trials": 1, "axes": [],
                "updated": updated, "created": (fm or {}).get("created")}

    def run_detail(self, run_id: str) -> dict:
        ref = self.ref(run_id)
        summary = self.run_summary(ref)
        if ref.kind == "study":
            manifest = _read_json(ref.path / "manifest.json") or {}
            spec = None
            try:
                import yaml

                with open(ref.path / "resolved_study.yaml", encoding="utf-8") as fh:
                    spec = yaml.safe_load(fh)
            except (OSError, ImportError):
                spec = None
            report = next((p for p in ("report/report.html", "report.html")
                           if (ref.path / p).is_file()), None)
            return {**summary, "environment": manifest.get("environment"),
                    "history": manifest.get("history", []), "spec": spec, "report": report}
        fm = _read_json(ref.path / "fit_manifest.json") or {}
        return {**summary, "environment": fm.get("environment"), "history": [],
                "spec": {k: fm.get(k) for k in ("command", "data_path", "condition", "settings")
                         if fm.get(k) is not None},
                "report": None}

    # ----------------------------------------------------------------- trials
    def _trial_dirs(self, ref: RunRef, trial_id: str) -> tuple[Path, Path | None, dict | None]:
        tdir = ref.path / "trials" / trial_id
        marker = _read_json(tdir / "COMPLETED.json")
        if marker and marker.get("attempt_dir"):
            return tdir, tdir / marker["attempt_dir"], marker
        attempts = sorted(tdir.glob("attempt-*"))
        return tdir, (attempts[-1] if attempts else None), marker

    def trials(self, ref_or_id: RunRef | str, *, light: bool = False) -> list[dict]:
        ref = self.ref(ref_or_id) if isinstance(ref_or_id, str) else ref_or_id
        if ref.kind == "fit":
            return [self._fit_as_trial(ref, light=light)]
        plan = _read_json(ref.path / "plan.json") or {}
        return [self._trial_row(ref, t, light=light) for t in plan.get("trials", [])]

    def _fit_as_trial(self, ref: RunRef, *, light: bool) -> dict:
        s = self._fit_summary(ref)
        row: dict[str, Any] = {"trial_id": "fit", "index": 0, "seed": None, "condition": {},
                               "planned_status": "planned", "status": s["status"],
                               "stage": None, "attempt": 1, "reason": None,
                               "updated": s["updated"], "path": ""}
        if (ref.path / "fit_manifest.json").is_file():
            row.update(self._artifact_summary(ref.path, light=light))
        return row

    def _trial_row(self, ref: RunRef, t: dict, *, light: bool) -> dict:
        tid = t["trial_id"]
        tdir, adir, marker = self._trial_dirs(ref, tid)
        stage_f = adir / "stage.txt" if adir else None
        updated = max(_mtime(tdir / "COMPLETED.json"), _mtime(stage_f) if stage_f else 0,
                      _mtime(adir / "events.jsonl") if adir else 0)
        key = (ref.run_id, tid, updated, light)
        if key in self._trial_cache:
            return self._trial_cache[key]
        row: dict[str, Any] = {
            "trial_id": tid, "index": t.get("index"), "seed": t.get("seed"),
            "condition": t.get("condition", {}), "planned_status": t.get("planned_status"),
            "reason": t.get("reason"), "attempt": None, "stage": None, "updated": updated,
            "path": adir.relative_to(ref.path).as_posix() if adir else None}
        if t.get("planned_status") == "unavailable":
            row["status"] = "unavailable"
        elif marker:
            row.update(status=marker.get("status"), attempt=marker.get("attempt"),
                       stage=marker.get("stage"), reason=marker.get("reason"))
        elif adir is not None:
            stage = stage_f.read_text().strip() if stage_f and stage_f.is_file() else None
            live = time.time() - updated < self.live_seconds
            row.update(status="running" if live else "interrupted", stage=stage,
                       attempt=int(adir.name.split("-")[-1]))
        else:
            row["status"] = "planned"
        if row["status"] == "completed" and adir is not None:
            row.update(self._artifact_summary(adir, light=light))
        self._trial_cache[key] = row
        return row

    def _artifact_summary(self, adir: Path, *, light: bool) -> dict:
        fm = _read_json(adir / "fit_manifest.json") or {}
        sel = _read_json(adir / "selected_equation.json")
        equation = latex = None
        complexity = _num((sel or {}).get("complexity"))
        if sel is not None:
            try:
                from ..experiments.artifacts import load_model

                model = load_model(sel)
                equation = str(model)
                latex = model.to_latex()
                complexity = _num(model.complexity())
            except Exception:  # artifact from another version: still list the trial
                equation = sel.get("infix")
        row: dict[str, Any] = {"equation": equation, "latex": latex, "complexity": complexity,
                               "runtime_seconds": _num(fm.get("runtime_seconds"))}
        metrics = _read_json(adir / "metrics.json") or []
        row["metrics"] = {
            f"{m.get('metric')}|{m.get('split')}|{m.get('scope')}|{m.get('target')}":
                _num(m.get("value")) for m in metrics if isinstance(m, dict)}
        if not light:
            row["metric_records"] = metrics
        return row

    def trial_detail(self, run_id: str, trial_id: str) -> dict:
        ref = self.ref(run_id)
        adir: Path | None
        if ref.kind == "fit":
            if trial_id != "fit":
                raise RunNotFound(trial_id)
            row, adir = self._fit_as_trial(ref, light=False), ref.path
        else:
            plan = _read_json(ref.path / "plan.json") or {}
            t = next((x for x in plan.get("trials", []) if x["trial_id"] == trial_id), None)
            if t is None:
                raise RunNotFound(trial_id)
            row = self._trial_row(ref, t, light=False)
            _, adir, _ = self._trial_dirs(ref, trial_id)
            row["seeds"] = t.get("seeds")
            row["data_condition_id"] = t.get("data_condition_id")
        row = dict(row)
        row["candidates"] = []
        row["trace"] = {}
        row["error"] = None
        if adir is None:
            return row
        cpath = adir / "candidates.jsonl"
        if cpath.is_file():
            with open(cpath, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        c = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    row["candidates"].append({
                        "target": c.get("target"), "infix": c.get("infix"),
                        "complexity": _num(c.get("complexity")), "rank": c.get("rank"),
                        "selected": bool(c.get("selected")), "engine": c.get("engine"),
                        "origin": c.get("origin"),
                        "train": _num((c.get("train") or {}).get("total")),
                        "validation": _num((c.get("validation") or {}).get("total")),
                        "validation_nmse": _num(((c.get("validation") or {}).get("terms")
                                                 or {}).get("nmse")),
                        "status": (c.get("validation") or c.get("train") or {}).get("status")})
        summary = _read_json(adir / "search_summary.json")
        if isinstance(summary, dict):
            for target, s in summary.items():
                if isinstance(s, dict):
                    row["trace"][target] = {
                        "engine": s.get("engine"), "termination": s.get("termination_reason"),
                        "budget_used": s.get("budget_used"), "points": [
                            {"step": p.get("generation", i), "best": _num(p.get("best_total")),
                             "median": _num(p.get("median_total"))}
                            for i, p in enumerate(s.get("trace") or [])
                            if isinstance(p, dict) and "best_total" in p]}
        if not row["trace"]:                       # still running: use the live events
            row["trace"] = self.live_trace(adir)
        err = _read_json(adir / "error.json")
        if err:
            row["error"] = err
        details = _read_json(adir / "details.json")
        if isinstance(details, dict):
            row["details"] = {k: v for k, v in details.items()
                              if k not in ("rollout",) and len(json.dumps(v, default=str)) < 20000}
        return row

    # ----------------------------------------------------------------- live
    @staticmethod
    def live_trace(adir: Path) -> dict:
        """Search curves from ``events.jsonl``; a restarted search starts a new segment."""
        events, _ = read_events(adir / "events.jsonl")
        out: dict[str, dict] = {}
        for e in events:
            if e.get("kind") == "search_start":
                tr = out.setdefault(e.get("target") or "y",
                                    {"engine": e.get("engine"), "points": [], "segments": 0})
                tr["segments"] += 1
                tr["max_steps"] = e.get("max_steps")
            elif e.get("kind") == "search":
                tr = out.setdefault(e.get("target") or "y",
                                    {"engine": e.get("engine"), "points": [], "segments": 1})
                tr["points"].append({"step": e.get("step"), "best": _num(e.get("best")),
                                     "median": _num(e.get("median")),
                                     "segment": max(tr["segments"], 1), "t": e.get("t")})
        return out

    def live(self, run_id: str) -> list[dict]:
        """Running trials with their stage and live search curves."""
        ref = self.ref(run_id)
        rows = []
        for t in self.trials(ref, light=True):
            if t["status"] != "running":
                continue
            adir = ref.path / t["path"] if t.get("path") is not None else None
            rows.append({"trial_id": t["trial_id"], "condition": t["condition"],
                         "seed": t["seed"], "stage": t["stage"],
                         "trace": self.live_trace(adir) if adir else {}})
        return rows
