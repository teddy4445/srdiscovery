"""Build a small log directory that exercises every capability, then open the board.

    python examples/demo_runs.py                 # writes runs/demo (about 1-2 minutes)
    python examples/demo_runs.py --live          # also starts a longer study in the
                                                 # background to watch live in the board
    srdiscovery board --logdir runs/demo         # http://localhost:6006

Each run is a normal study or fit output, so the same folder also works with
`srdiscovery report`, `study resume` and `compare`. Uses only the library (no `srbench`).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import srdiscovery

HERE = Path(__file__).resolve().parent

SMALL = {"max_generations": 12, "population_size": 120}

STUDIES = {
    # direct and dynamical SR, clean vs noisy, two seeds
    "01-core": {
        "study_id": "core", "seeds": [11, 23],
        "matrix": {"problem": ["algebraic/hooke", "ode/simple_harmonic_oscillator"],
                   "noise": [0.0, 0.02], "engine": ["native_gp"]},
    },
    # feature-group search vs plain SR on the same splits
    "02-feature-groups": {
        "study_id": "feature-groups", "seeds": [1],
        "matrix": {"problem": ["algebraic/settling_sphere_stokes"], "noise": [0.0],
                   "engine": ["native_gp"], "workflow": ["feature_group_search", "direct"]},
        "workflow_options": {"feature_group_search": {
            "feature_groups": "from_generator", "ga_runs": 2,
            "feature_selection": {"population": 8, "generations": 3}}},
    },
    # hidden masses: observed-only vs latent reconstruction
    "03-partial-observability": {
        "study_id": "partial-observability", "seeds": [1, 2],
        "workflow": "partial_observability",
        "matrix": {"problem": ["events/two_body_collision"], "noise": [0.0],
                   "engine": ["native_gp"], "observation": ["full", "masses"],
                   "reconstruction": ["none", "gaussian_mixture"]},
        "masks": {"masses": {"hidden": ["m1", "m2"], "kind": "static"}},
        "exclude": [{"observation": "full", "reconstruction": "gaussian_mixture"}],
        "workflow_options": {"partial_observability": {"side_information": ["v2"]}},
    },
    # teacher distillation: k-NN teacher, in-sample vs cross-fitted targets
    "04-distillation": {
        "study_id": "distillation", "seeds": [1, 2],
        "workflow": "output_distillation",
        "matrix": {"problem": ["algebraic/friedman1"], "noise": [0.0], "engine": ["native_gp"],
                   "target_mode": ["in_sample", "cross_fit"]},
        "workflow_options": {"output_distillation": {"teacher": "knn"}},
    },
    # graph-regularised scoring: tabular vs dual objective
    "05-graph": {
        "study_id": "graph", "seeds": [1, 2],
        "workflow": "graph",
        "matrix": {"problem": ["algebraic/hooke"], "noise": [0.05], "engine": ["native_gp"],
                   "representation": ["tabular", "dual"]},
        "workflow_options": {"graph": {"mode": "tabular", "encoder_options": {
            "hidden": 8, "embedding": 4, "steps": 60}}},
    },
    # generative enrichment of sparse heat fields
    "06-enrichment": {
        "study_id": "enrichment", "seeds": [1],
        "workflow": "generative_enrichment",
        "matrix": {"problem": ["pde/heat_2d"], "noise": [0.0], "engine": ["native_gp"],
                   "enrichment": ["real_only", "interpolation", "generative_physics"],
                   "retained_frames": [4]},
        "budget": {"max_generations": 6, "population_size": 60},
        "workflow_options": {"generative_enrichment": {"pipeline_options": {"steps": 40}}},
    },
}

LIVE = {
    "study_id": "live", "seeds": [1, 2, 3],
    "matrix": {"problem": ["algebraic/stefan_boltzmann", "algebraic/beer_lambert"],
               "noise": [0.0, 0.05], "engine": ["native_gp"]},
    "budget": {"max_generations": 150, "population_size": 600, "early_stop_patience": 1000},
}


def study(spec: dict) -> dict:
    return {"schema_version": 1, "budget": SMALL, **spec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default="runs/demo")
    ap.add_argument("--live", action="store_true", help="start a long study in the background")
    ap.add_argument("--fresh", action="store_true", help="delete the output folder first")
    a = ap.parse_args(argv)
    out = Path(a.output)
    if a.fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    fit_dir = out / "00-fit-hooke"
    if not fit_dir.exists():
        print("fit: Hooke's law from CSV (CLI)")
        subprocess.run([sys.executable, "-m", "srdiscovery", "fit", str(HERE / "data/hooke.csv"),
                        "--target", "force", "--seed", "11", "--output", str(fit_dir)],
                       check=True, stdout=subprocess.DEVNULL)
    for name, spec in STUDIES.items():
        run_dir = out / name
        if (run_dir / "manifest.json").exists():
            print(f"{name}: already done")
            continue
        print(f"{name}: running")
        m = srdiscovery.run_study(study(spec), output_dir=run_dir)
        print(f"{name}: {m.status} {m.counts}")
        srdiscovery.generate_report(run_dir, run_dir / "report")

    if a.live:
        live_dir = out / "99-live"
        if live_dir.exists():
            shutil.rmtree(live_dir)
        spec = Path(out / "live_study.yaml")
        import yaml

        spec.write_text(yaml.safe_dump(study(LIVE)))
        subprocess.Popen([sys.executable, "-m", "srdiscovery", "study", "run", str(spec),
                          "--output", str(live_dir), "--jobs", "2"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("live study started in the background (about 3 minutes)")
    print(f"\nnext: srdiscovery board --logdir {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
