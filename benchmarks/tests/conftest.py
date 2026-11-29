"""Shared fixtures. Thread counts are pinned for deterministic numerics."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks"


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    """Run from the repository root; the srbench catalog is registered by its extension."""
    monkeypatch.chdir(REPO)


@pytest.fixture
def repo() -> Path:
    return REPO


SMALL_BUDGET = {"max_generations": 12, "population_size": 100}


@pytest.fixture
def small_budget() -> dict:
    return dict(SMALL_BUDGET)


def write_study(path: Path, **overrides) -> Path:
    import yaml

    spec = {
        "schema_version": 1,
        "study_id": "test-study",
        "seeds": [11, 23],
        "matrix": {"problem": ["algebraic/hooke"], "noise": [0.0, 0.02]},
        "budget": dict(SMALL_BUDGET),
        "selection": {"partition": "validation", "policy": "pareto_error_complexity"},
    }
    spec.update(overrides)
    path.write_text(yaml.safe_dump(spec))
    return path


def pytest_addoption(parser):
    parser.addoption("--run-reference", action="store_true", default=False,
                     help="run reference-profile recovery tests (minutes each; nightly CI)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-reference"):
        return
    skip = pytest.mark.skip(reason="reference-profile test; use --run-reference (nightly CI)")
    for item in items:
        if item.get_closest_marker("reference") is not None:
            item.add_marker(skip)
