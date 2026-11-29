"""Registered through the ``srdiscovery.extensions`` entry point: makes the benchmark
generators, problem catalog, physics systems and original-code compatibility shims
available to the library's registries."""

from srdiscovery.systems.catalog import register_problem_path

from . import PROBLEMS
from . import compat as _compat  # noqa: F401  (prompt templates, reply parsers)
from . import generators as _generators  # noqa: F401  (registers generators)
from . import physics as _physics  # noqa: F401  (declared physics systems)

register_problem_path(PROBLEMS)
