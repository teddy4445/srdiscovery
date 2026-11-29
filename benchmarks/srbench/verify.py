"""Golden-value checks for paper smoke recipes (``srdiscovery verify-smoke``).

The smoke recipes are deterministic for a pinned numeric stack. ``verify-smoke`` runs
each recipe (or reads an existing run directory), extracts a small set of headline
values per trial condition - trial status, selected equation, test/validation metrics
- and compares them with ``benchmarks/tests/golden/smoke_metrics.json`` under explicit
tolerances. Equations are compared only with ``--strict`` (string identity is
fragile across platforms); numeric metrics use ``|a - b| <= atol + rtol * |b|``.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GOLDEN_SCHEMA = 1
DEFAULT_TOLERANCE = {"rtol": 1e-6, "atol": 1e-9}
#: Looser tolerances for metrics that integrate ODE/PDE solutions or train networks.
METRIC_TOLERANCE = {
    "rollout_nmse": {"rtol": 1e-4, "atol": 1e-8},
    "rollout_position_rmse": {"rtol": 1e-4, "atol": 1e-8},
    "rollout_velocity_nmse": {"rtol": 1e-4, "atol": 1e-8},
    "field_nmse": {"rtol": 1e-4, "atol": 1e-8},
}
HEADLINE = {("nmse", "test"), ("r2", "test"), ("nmse", "validation"), ("rollout_nmse", "test"),
            ("structure_recovered", "test"), ("field_nmse", "validation"),
            ("event_class_agreement", "test"), ("rollout_position_rmse", "test")}


def _condition_key(row: dict) -> str:
    cond = {k[5:]: v for k, v in row.items() if k.startswith("cond_") and v is not None}
    return json.dumps({"seed": row.get("seed"), **cond}, sort_keys=True)


def collect(run_dir: str | Path) -> dict:
    """Headline values per condition from a study run directory."""
    import pyarrow.parquet as pq

    run_dir = Path(run_dir)
    trials = pq.read_table(run_dir / "trials.parquet").to_pylist()
    metrics = pq.read_table(run_dir / "metrics.parquet").to_pylist() if (
        run_dir / "metrics.parquet").exists() else []
    out: dict[str, dict] = {}
    for t in trials:
        out[_condition_key(t)] = {"status": t["status"], "equation": t.get("equation"),
                                  "metrics": {}}
    for m in metrics:
        if (m["metric"], m["split"]) not in HEADLINE or m["value"] is None:
            continue
        key = _condition_key(m)
        if key in out:
            out[key]["metrics"][f"{m['target']}|{m['scope']}|{m['metric']}|{m['split']}"] = \
                float(m["value"])
    return out


@dataclass
class Mismatch:
    recipe: str
    condition: str
    field: str
    expected: object
    observed: object

    def __str__(self) -> str:
        return (f"{self.recipe} {self.condition}: {self.field} expected {self.expected!r}, "
                f"observed {self.observed!r}")


def compare(recipe: str, golden: dict, observed: dict, *, strict: bool = False) -> list[Mismatch]:
    out: list[Mismatch] = []
    for cond, g in golden.items():
        o = observed.get(cond)
        if o is None:
            out.append(Mismatch(recipe, cond, "condition", "present", "missing"))
            continue
        if g["status"] != o["status"]:
            out.append(Mismatch(recipe, cond, "status", g["status"], o["status"]))
        if strict and g.get("equation") != o.get("equation"):
            out.append(Mismatch(recipe, cond, "equation", g.get("equation"), o.get("equation")))
        for k, gv in g["metrics"].items():
            ov = o["metrics"].get(k)
            tol = METRIC_TOLERANCE.get(k.split("|")[2], DEFAULT_TOLERANCE)
            if ov is None or not np.isclose(ov, gv, rtol=tol["rtol"], atol=tol["atol"],
                                            equal_nan=True):
                out.append(Mismatch(recipe, cond, k, gv, ov))
    for cond in observed.keys() - golden.keys():
        out.append(Mismatch(recipe, cond, "condition", "absent", "unexpected extra condition"))
    return out


def stack_fingerprint() -> dict:
    import numpy
    import scipy

    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "machine": platform.machine()}


def runnable_recipes(papers_dir: str | Path) -> list[str]:
    from .reproduce import component_state, load_recipe

    out = []
    for d in sorted(Path(papers_dir).iterdir()):
        if not (d / "smoke.yaml").is_file():
            continue
        r = load_recipe(d, "smoke")
        if r.get("study") and all(component_state(c)[0] == "implemented"
                                  for c in r.get("requires", [])):
            out.append(d.name)
    return out


def verify_smoke(*, papers_dir: str | Path, golden_path: str | Path,
                 output_dir: str | Path, recipes: list[str] | None = None,
                 update: bool = False, strict: bool = False, reuse: bool = False,
                 log=print) -> tuple[list[Mismatch], dict]:
    from .reproduce import reproduce

    golden_path = Path(golden_path)
    golden = json.loads(golden_path.read_text()) if golden_path.exists() else {
        "schema_version": GOLDEN_SCHEMA, "recipes": {}}
    recipes = recipes or runnable_recipes(papers_dir)
    mismatches: list[Mismatch] = []
    observed_all = {}
    for name in recipes:
        out = Path(output_dir) / name
        if not (reuse and (out / "run" / "trials.parquet").exists()):
            reproduce(Path(papers_dir) / name, profile="smoke", output=out)
        observed = collect(out / "run")
        observed_all[name] = observed
        if update:
            continue
        if name not in golden["recipes"]:
            mismatches.append(Mismatch(name, "*", "golden", "recorded", "missing (run --update)"))
            continue
        mm = compare(name, golden["recipes"][name]["conditions"], observed, strict=strict)
        log(f"{name}: {'ok' if not mm else f'{len(mm)} mismatch(es)'}")
        mismatches += mm
    if update:
        for name, obs in observed_all.items():
            golden["recipes"][name] = {"conditions": obs}
        golden["stack"] = stack_fingerprint()
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
        log(f"golden values written to {golden_path}")
    return mismatches, golden.get("stack", {})
