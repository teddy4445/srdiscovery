"""Search contracts, objectives, selection and engines."""

from .objectives import ErrorComplexityObjective, fit_affine, nmse, refine_constants
from .protocol import (
    COUPLING_MODES,
    BackendCapabilities,
    Candidate,
    CandidateEvaluator,
    CandidateSet,
    ScoreBreakdown,
    ScoringContext,
    SearchBudget,
    SearchEngine,
    SearchProblem,
)
from .selection import ParetoArchive, SelectionPolicy

__all__ = [
    "COUPLING_MODES",
    "BackendCapabilities",
    "Candidate",
    "CandidateEvaluator",
    "CandidateSet",
    "ErrorComplexityObjective",
    "ParetoArchive",
    "ScoreBreakdown",
    "ScoringContext",
    "SearchBudget",
    "SearchEngine",
    "SearchProblem",
    "SelectionPolicy",
    "fit_affine",
    "nmse",
    "refine_constants",
]
