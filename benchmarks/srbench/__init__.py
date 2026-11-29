"""srbench: paper benchmark suites for the ``srdiscovery`` library.

Not part of the library. The eight papers that motivated ``srdiscovery``'s features are
kept here as *benchmarks*: their data generators (with the papers' parameter ranges),
problem definitions, study recipes (``benchmarks/papers``), bug-compatible ports of
original code (``srbench.compat``), the smoke/reference/paper reproduction runner and the
feature-provenance audit. The library never imports this package; it is loaded through
the ``srdiscovery.extensions`` entry point when installed.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT.parent / "papers"
PROBLEMS = ROOT / "problems"
SUITES = ROOT / "suites"

__all__ = ["PAPERS", "PROBLEMS", "ROOT", "SUITES"]
