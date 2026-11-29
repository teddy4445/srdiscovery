"""Scientist-in-the-loop review of a study run (``srdiscovery review``).

* ``list`` shows, per trial, the selected equation and its candidate archive with
  stable indices (``rank`` in ``candidates.jsonl``).
* ``decide`` appends an accept/reject decision for one candidate to ``review.jsonl``
  in the run directory (append-only; the reviewer, time and candidate key are stored,
  so a decision cannot silently move to a different expression).
* ``revise`` writes a new study revision: the resolved study of the run with a bumped
  ``study_id``, a ``revision`` block (parent study and run, every decision, the
  amendments) and the amendments materialised - declared unit priors become hard
  ``units`` objectives added to the ``objective`` axis next to ``default``, so the
  revised study measures the effect of the prior against the unconstrained control.
"""

from __future__ import annotations

import getpass
from pathlib import Path

from ._seeding import stable_hash
from .experiments.store import now_iso, read_json, read_jsonl, read_yaml, write_yaml

DECISIONS = ("accept", "reject")


def candidates(run_dir: str | Path, trial_id: str | None = None) -> list[dict]:
    rows = read_jsonl(Path(run_dir) / "candidates.jsonl")
    return [r for r in rows if trial_id is None or r["trial_id"] == trial_id]


def list_run(run_dir: str | Path, *, top: int = 8) -> str:
    run_dir = Path(run_dir)
    trials = {t["trial_id"]: t for t in read_json(run_dir / "plan.json")["trials"]}
    by_trial: dict[str, list[dict]] = {}
    for c in candidates(run_dir):
        by_trial.setdefault(c["trial_id"], []).append(c)
    decided = {(d["trial_id"], d["rank"]): d["decision"] for d in decisions(run_dir)}
    lines = []
    for tid, cs in by_trial.items():
        lines.append(f"{tid} {trials.get(tid, {}).get('condition', {})}")
        for c in sorted(cs, key=lambda c: c.get("rank", 0))[:top]:
            mark = "*" if c.get("selected") else " "
            dec = decided.get((tid, c.get("rank")))
            val = (c.get("validation") or {}).get("terms", {}).get("nmse")
            lines.append(f"  {mark}[{c.get('rank')}] cx={c['complexity']:g} "
                         f"val_nmse={val if val is None else f'{val:.4g}'} "
                         f"{c['target']} = {c['infix']}" + (f"  <{dec}>" if dec else ""))
    return "\n".join(lines)


def decisions(run_dir: str | Path) -> list[dict]:
    p = Path(run_dir) / "review.jsonl"
    return read_jsonl(p) if p.is_file() else []


def decide(run_dir: str | Path, *, trial_id: str, rank: int, decision: str,
           note: str = "", reviewer: str | None = None) -> dict:
    import json

    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    match = [c for c in candidates(run_dir, trial_id) if c.get("rank") == rank]
    if not match:
        raise KeyError(f"no candidate rank {rank} in trial {trial_id}")
    c = match[0]
    rec = {"trial_id": trial_id, "rank": rank, "decision": decision, "note": note,
           "expression": c["infix"], "target": c["target"],
           "candidate_key": stable_hash(c["expression"], 16),
           "reviewer": reviewer or getpass.getuser(), "at": now_iso()}
    with open(Path(run_dir) / "review.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def revise(run_dir: str | Path, output: str | Path, *, unit_priors: dict[str, str] | None = None,
           prior_mode: str = "hard", note: str = "") -> dict:
    run_dir = Path(run_dir)
    study = read_yaml(run_dir / "resolved_study.yaml")
    man = read_json(run_dir / "manifest.json")
    parent = study["study_id"]
    rev_n = int(study.get("revision", {}).get("number", 0)) + 1
    base = parent.split("-rev")[0]
    study["study_id"] = f"{base}-rev{rev_n}"
    amendments = {}
    if unit_priors:
        study.setdefault("objectives", {})["reviewed_units"] = {
            "kind": "units", "mode": prior_mode, "units": dict(unit_priors),
            "source": "declared"}
        axis = list(study.setdefault("matrix", {}).get("objective", ["default"]))
        study["matrix"]["objective"] = axis + ["reviewed_units"] if "reviewed_units" not in axis \
            else axis
        amendments["unit_priors"] = {"mode": prior_mode, "units": dict(unit_priors)}
    study["revision"] = {"number": rev_n, "parent_study": parent, "parent_run": str(run_dir),
                         "parent_code": man.get("fingerprints", {}).get("code"),
                         "decisions": decisions(run_dir), "amendments": amendments,
                         "note": note, "at": now_iso()}
    write_yaml(output, study)
    return study
