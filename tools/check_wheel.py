"""Build the library wheel and sdist, check their contents and smoke-test it in a clean venv.

Usage (repository root):  uv run python tools/check_wheel.py
Fails if the wheel misses package data or contains benchmark/paper material, or if the
installed wheel cannot import, list engines, load a built-in problem and fit Hooke's law.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("srdiscovery/__init__.py", "srdiscovery/py.typed",
            "srdiscovery/systems/problems/algebraic/hooke.yaml",
            "srdiscovery/board/static/index.html", "srdiscovery/board/static/app.css",
            "srdiscovery/board/static/app.js", "srdiscovery/board/static/charts.js",
            "srdiscovery/board/static/favicon.svg", "srdiscovery/board/static/acml-logo.svg",
            "srdiscovery/board/static/acml-logo-white.svg",
            "srdiscovery/_docs/docs/credits.md", "srdiscovery/_docs/docs/assets/logo.svg",
            "srdiscovery/_docs/mkdocs.yml", "srdiscovery/_docs/docs/index.md",
            "srdiscovery/_docs/docs/tutorials/board.md",
            "srdiscovery/_docs/examples/workflows/distillation.py")
FORBIDDEN = ("benchmarks/", "papers/", "tests/", "examples/")   # top-level paths

SMOKE = r"""
import numpy as np, srdiscovery
from srdiscovery.plugins import registry, load_extensions
from srdiscovery.systems import load_problem
from srdiscovery.sklearn import SymbolicRegressor
assert load_extensions() == {}, "no extensions should be installed"
assert "native_gp" in registry.names()
gen = load_problem("algebraic/hooke").generate(seed=0)
rng = np.random.default_rng(0); X = rng.uniform(0.1, 1, (100, 2))
est = SymbolicRegressor(budget={"max_generations": 10, "population_size": 80}).fit(X, -3 * X[:, 0] * X[:, 1])
assert est.score(X, -3 * X[:, 0] * X[:, 1]) > 0.99, est.equation_
from srdiscovery.board.manual import Manual
m = Manual()
assert m.available and "_docs" in str(m.root), m.root
assert "fit_feature_groups" in m.render("reference/discover.md")["html"]
assert m.render("examples/distillation.md")["html"].count("srdiscovery.distill") >= 1
print("wheel smoke ok:", srdiscovery.__version__, est.equation_, "| docs pages:", len(m.pages))
"""


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, **kw)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        dist = Path(tmp) / "dist"
        run(["uv", "build", "--package", "sr-ecosystem", "--out-dir", str(dist)], cwd=ROOT)
        import tarfile

        sdist = next(dist.glob("sr_ecosystem-*.tar.gz"))
        with tarfile.open(sdist) as tf:
            sleaked = [n for n in tf.getnames() if "benchmarks/" in n or "srbench" in n]
        if sleaked:
            print("sdist contains benchmark material:", sleaked[:10])
            return 1
        wheel = next(dist.glob("sr_ecosystem-*.whl"))
        names = zipfile.ZipFile(wheel).namelist()
        missing = [r for r in REQUIRED if r not in names]
        leaked = [n for n in names if n.startswith(FORBIDDEN) or "srbench" in n
                  or n.endswith(".mp4")]   # the intro video stays on the website
        print(f"{wheel.name}: {len(names)} files")
        if missing or leaked:
            print("missing:", missing, "\nforbidden:", leaked[:20])
            return 1
        venv = Path(tmp) / "venv"
        run(["uv", "venv", "--python", f"{sys.version_info.major}.{sys.version_info.minor}",
             str(venv)])
        py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        run(["uv", "pip", "install", "--python", str(py), str(wheel), "markdown"])
        run([str(py), "-c", SMOKE], cwd=tmp)
        run([str(py), "-m", "srdiscovery", "engines"], cwd=tmp, capture_output=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
