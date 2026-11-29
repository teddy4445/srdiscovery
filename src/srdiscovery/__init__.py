"""srdiscovery: a library for scientific symbolic regression and equation discovery."""

from ._version import __version__
from .api import (
    FitResult,
    RunManifest,
    fit,
    fit_dynamics,
    fit_observations,
    generate_report,
    load_fit,
    load_run,
    resume_study,
    run_study,
)
from .data.schema import ObservationSet
from .discover import (
    distill,
    fit_closure,
    fit_enriched,
    fit_feature_groups,
    fit_graph,
    fit_partial_observability,
)

__all__ = [
    "FitResult",
    "ObservationSet",
    "distill",
    "fit_closure",
    "fit_enriched",
    "fit_feature_groups",
    "fit_graph",
    "fit_partial_observability",
    "RunManifest",
    "__version__",
    "fit",
    "fit_dynamics",
    "fit_observations",
    "generate_report",
    "load_fit",
    "load_run",
    "resume_study",
    "run_study",
]
