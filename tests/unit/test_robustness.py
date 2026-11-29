"""Robustness: per-trial timeout, parallel determinism, content cache, dataset manifests,
replay-fixture stack header, unit priors and report statistics."""

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from srdiscovery.experiments import run_study

HOOKE = {"schema_version": 1, "study_id": "rb", "seeds": [1, 2],
         "matrix": {"problem": ["algebraic/hooke"]},
         "budget": {"max_generations": 4, "population_size": 30}}


def test_timeout_is_recorded_with_stage_and_kept_in_denominators(tmp_path):
    spec = {**HOOKE, "budget": {"max_generations": 400, "population_size": 400},
            "max_trial_seconds": 0.01}
    man = run_study(spec, output_dir=tmp_path / "r")
    assert man.counts == {"timed_out": 2}
    rows = pq.read_table(tmp_path / "r" / "trials.parquet").to_pylist()
    assert all(r["status"] == "timed_out" and r["stage"] in ("materialize", "search")
               for r in rows)
    assert man.status == "completed_with_failures"


def test_parallel_jobs_match_sequential(tmp_path):
    a = run_study(HOOKE, output_dir=tmp_path / "seq")
    b = run_study(HOOKE, output_dir=tmp_path / "par", jobs=2)
    eq = lambda m: [r["equation"] for r in sorted(m.trials, key=lambda r: r["index"])]  # noqa
    assert eq(a) == eq(b) and b.counts == {"completed": 2}


def test_content_cache_reuses_identical_fit_only():
    from srdiscovery import cache

    cache.clear()
    X = np.arange(6.0).reshape(3, 2)
    calls = []
    build = lambda: calls.append(1) or object()  # noqa: E731
    k1 = cache.content_key("teacher:knn", {"k": 3}, X, X[:, 0])
    o1, o2 = cache.fitted(k1, build), cache.fitted(k1, build)
    k2 = cache.content_key("teacher:knn", {"k": 3}, X + 1e-12, X[:, 0])
    cache.fitted(k2, build)
    assert o1 is o2 and len(calls) == 2 and cache.STATS == {"hits": 1, "misses": 2}


def test_fetch_verifies_sha256_and_records_missing_inputs(tmp_path):
    from srdiscovery.datasets import fetch

    src = tmp_path / "remote.csv"
    src.write_text("a,b\n1,2\n")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    man = tmp_path / "data_manifest.yaml"
    man.write_text(yaml.safe_dump({"schema_version": 1, "recipe_id": "t", "sources": [
        {"id": "good", "url": src.as_uri(), "path": "good.csv", "sha256": digest},
        {"id": "bad", "url": src.as_uri(), "path": "bad.csv", "sha256": "0" * 64},
        {"id": "restricted", "restricted": True, "retrieval": "request from owners"},
        {"id": "undefined", "description": "versions not pinned"}]}))
    st = fetch(man, tmp_path / "data")
    states = {s["id"]: s["state"] for s in st["sources"]}
    assert states == {"good": "downloaded", "bad": "checksum_mismatch",
                      "restricted": "missing_input", "undefined": "missing_input"}
    st2 = fetch(man, tmp_path / "data", offline=True)
    assert {s["id"]: s["state"] for s in st2["sources"]}["good"] == "verified"
    assert json.loads((tmp_path / "data" / "fetch_status.json").read_text())["offline"]


def test_replay_miss_names_stack_mismatch():
    from srdiscovery.knowledge.llm.providers import ReplayMiss, ReplayProvider

    p = ReplayProvider("m", "r", fixture_header={"numpy": "0.0.1", "scipy": "0.0.1"})
    with pytest.raises(ReplayMiss, match="numpy: recorded 0.0.1"):
        p.generate("prompt")


def test_fixture_has_stack_header():
    from srdiscovery.knowledge.llm.cache import ScoreCache

    c = ScoreCache("tests/fixtures/llm/hooke_heuristic_replay.jsonl", read_only=True)
    assert {"numpy", "scipy", "python"} <= set(c.header) and len(c) > 0


def test_unit_prior_hard_soft_and_misleading(tmp_path):
    spec = {**HOOKE, "seeds": [1], "matrix": {"problem": ["algebraic/hooke"],
            "objective": ["default", "hard", "soft", "misleading"]},
            "budget": {"max_generations": 8, "population_size": 80},
            "objectives": {"hard": {"kind": "units", "mode": "hard"},
                           "soft": {"kind": "units", "mode": "soft", "weight": 0.5},
                           "misleading": {"kind": "units", "mode": "hard",
                                          "source": "misleading", "units": {"k": "N/m^2"}}}}
    run_study(spec, output_dir=tmp_path / "u")
    rows = {r["cond_objective"]: r for r in
            pq.read_table(tmp_path / "u" / "trials.parquet").to_pylist()}
    mets = pq.read_table(tmp_path / "u" / "metrics.parquet").to_pylist()
    consistent = {m["cond_objective"]: m["value"] for m in mets if m["metric"] == "unit_consistent"}
    assert consistent["hard"] == 1.0 and consistent["soft"] == 1.0
    assert rows["misleading"]["status"] == "failed"  # every candidate violates the wrong prior


def test_report_has_uncertainty_and_paired_tests(tmp_path):
    from srdiscovery.experiments.report import generate_report

    spec = {**HOOKE, "seeds": [1, 2, 3], "matrix": {"problem": ["algebraic/hooke"],
            "objective": ["default", "soft"]},
            "objectives": {"soft": {"kind": "units", "mode": "soft"}}}
    run_study(spec, output_dir=tmp_path / "s")
    md = generate_report(tmp_path / "s").read_text()
    assert "## Uncertainty" in md and "## Paired comparisons" in md
    assert "| objective | soft | default | 3 |" in md
