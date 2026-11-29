"""Persist and reload discovery results (one directory per fit or trial attempt)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..expressions.models import load_model
from ..expressions.normalize import simplify
from ..workflows.direct import DiscoveryResult
from .store import (
    RUN_SCHEMA_VERSION,
    environment_record,
    now_iso,
    read_json,
    read_jsonl,
    read_parquet,
    sha256_file,
    write_json,
    write_jsonl,
    write_parquet,
)

ARTIFACTS = (
    "selected_equation.json",
    "candidates.jsonl",
    "search_summary.json",
    "splits.parquet",
    "metrics.parquet",
    "metrics.json",
    "details.json",
)


def candidate_records(result: DiscoveryResult) -> list[dict]:
    out = []
    for target, cs in result.candidate_sets.items():
        for rank, c in enumerate(cs.candidates):
            d = c.to_dict()
            d["canonical"] = str(simplify(c.expression))
            out.append({"target": target, "rank": rank, "selected": rank == result.selected[target],
                        "engine": cs.engine, "coupling_mode": cs.coupling_mode, **d})
    return out


def write_discovery_artifacts(directory: str | Path, result: DiscoveryResult, *,
                              manifest: dict[str, Any] | None = None) -> dict[str, str]:
    """Write all artifacts atomically; the manifest (with hashes) is written last."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    sel = result.model.to_dict()
    sel["selection"] = {t: {"index": i, "policy": result.settings.selection.to_dict()}
                        for t, i in result.selected.items()}
    write_json(d / "selected_equation.json", sel)
    write_jsonl(d / "candidates.jsonl", candidate_records(result))
    write_json(d / "search_summary.json", {
        t: {**cs.summary(), "trace": cs.trace} for t, cs in result.candidate_sets.items()
    })
    split_rows = result.split.records()
    write_parquet(d / "splits.parquet", split_rows, ["unit", "unit_id", "partition"])
    recs = result.metric_records()
    write_parquet(d / "metrics.parquet", recs)
    write_json(d / "metrics.json", recs)
    write_json(d / "details.json", {"kind": result.kind, "split": result.split.to_dict(),
                                    **result.details})
    hashes = {name: sha256_file(d / name) for name in ARTIFACTS}
    write_json(d / "fit_manifest.json", {
        "schema_version": RUN_SCHEMA_VERSION,
        "kind": "fit",
        "workflow": result.kind,
        "created": now_iso(),
        "settings": result.settings.to_dict(),
        "dataset": result.dataset,
        "data_fingerprint": result.data_fingerprint,
        "runtime_seconds": result.runtime_seconds,
        "environment": environment_record(),
        "artifacts": hashes,
        **(manifest or {}),
    })
    return hashes


def verify_artifacts(directory: str | Path, hashes: dict[str, str] | None = None) -> list[str]:
    """Return a list of problems (empty when every artifact matches its hash)."""
    d = Path(directory)
    problems = []
    if hashes is None:
        mf = d / "fit_manifest.json"
        if not mf.is_file():
            return ["missing fit_manifest.json"]
        hashes = read_json(mf).get("artifacts", {})
    for name, h in hashes.items():
        p = d / name
        if not p.is_file():
            problems.append(f"missing {name}")
        elif sha256_file(p) != h:
            problems.append(f"hash mismatch for {name}")
    return problems


def load_discovery(directory: str | Path) -> dict[str, Any]:
    """Load persisted artifacts (no search is run)."""
    d = Path(directory)
    return {
        "manifest": read_json(d / "fit_manifest.json"),
        "model": load_model(read_json(d / "selected_equation.json")),
        "selected": read_json(d / "selected_equation.json"),
        "candidates": read_jsonl(d / "candidates.jsonl"),
        "search_summary": read_json(d / "search_summary.json"),
        "splits": read_parquet(d / "splits.parquet"),
        "metrics": read_json(d / "metrics.json"),
        "details": read_json(d / "details.json"),
    }
