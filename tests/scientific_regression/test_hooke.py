"""Hooke's law end-to-end: public API and installed CLI."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import srdiscovery
from srdiscovery.expressions import numeric_equivalence, parse
from srdiscovery.systems import load_problem


@pytest.mark.parametrize("noise", [0.0, 0.02])
def test_api_fit_recovers_hooke(noise, small_budget):
    gen = load_problem("algebraic/hooke").generate(seed=11, noise=noise)
    obs = gen.observations
    X = {v: obs.columns[v] for v in ("k", "x", "mass")}
    res = srdiscovery.fit(X, obs.columns["force"], seed=11, budget=small_budget,
                          grammar={"operators": {"add": 1, "sub": 1, "mul": 1, "pdiv": 0.5},
                                   "max_depth": 4, "max_size": 15}, target_name="force")
    assert numeric_equivalence(res.best_equation.expression, parse("-(k*x)"), X,
                               rtol=0.02).equivalent
    held = load_problem("algebraic/hooke").generate(seed=99, noise=noise).observations
    Xh = {v: held.columns[v] for v in ("k", "x", "mass")}
    m = {r["metric"]: r["value"] for r in res.evaluate(Xh, held.columns["force"],
                                                         reference="-(k*x)")}
    assert m["r2"] > 0.99 and m["structure_recovered"] == 1.0
    np.testing.assert_allclose(res.predict(Xh), res.best_equation.evaluate(Xh))


def test_fit_with_outer_split_save_load_roundtrip(tmp_path, small_budget):
    gen = load_problem("algebraic/hooke").generate(seed=5, noise=0.01)
    res = srdiscovery.fit_observations(gen.observations, target="force", seed=5,
                                       budget=small_budget, reference="-(k*x)")
    # the reference reaches only the evaluation metrics, never the search problem
    assert any(m["metric"] == "structure_recovered" and m["split"] == "test" for m in res.metrics)
    res.save(tmp_path / "fit")
    loaded = srdiscovery.load_fit(tmp_path / "fit")
    X = {v: gen.observations.columns[v] for v in ("k", "x", "mass")}
    np.testing.assert_array_equal(loaded.predict(X), res.predict(X))
    assert loaded.split.to_dict() == res.split.to_dict()
    assert len(loaded.candidates) == len(res.candidates)


def _cli() -> list[str]:
    exe = shutil.which("srdiscovery", path=str(Path(sys.executable).parent))
    return [exe] if exe else [sys.executable, "-m", "srdiscovery"]


def run(*args, check=True):
    return subprocess.run([*_cli(), *args], capture_output=True, text=True, check=check)


@pytest.mark.slow
def test_cli_fit_evaluate_report(tmp_path, repo):
    out = tmp_path / "hooke"
    r = run("fit", str(repo / "examples/data/hooke.csv"), "--target", "force", "--engine",
            "native_gp", "--seed", "11", "--output", str(out), "--generations", "15",
            "--population", "120", "--reference=-(k*x)")
    assert "selected: force" in r.stdout
    for f in ("candidates.jsonl", "selected_equation.json", "splits.parquet", "metrics.parquet",
              "fit_manifest.json", "report/report.md"):
        assert (out / f).is_file(), f
    sel = json.loads((out / "selected_equation.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    rec = [m for m in metrics if m["metric"] == "structure_recovered"]
    assert rec and rec[0]["value"] == 1.0 and rec[0]["split"] == "test"
    assert sel["variables"] == ["k", "x", "mass"]
    first = (out / "report/report.md").read_bytes()
    run("report", str(out), "--output", str(out / "report"))
    assert (out / "report/report.md").read_bytes() == first  # regenerated identically
    ev = run("evaluate", str(out), "--data", str(repo / "examples/data/hooke_heldout.csv"),
             "--reference=-(k*x)")
    assert "structure_recovered = 1" in ev.stdout
