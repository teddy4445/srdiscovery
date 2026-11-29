"""``srdiscovery board``: a self-hosted web dashboard for fits and studies.

Like TensorBoard for training runs: point it at a directory that holds runs (study
outputs, ``srdiscovery fit`` outputs) and it shows progress, trial status, search
convergence, Pareto fronts, selected equations and metrics, updating live while runs
are in progress. Needs the ``board`` extra (FastAPI + uvicorn)::

    pip install "sr-ecosystem[board]"
    srdiscovery board --logdir runs            # http://localhost:6006
"""

from .store import LogdirStore

__all__ = ["LogdirStore", "create_app", "serve"]


def create_app(logdir, **kw):
    from .app import create_app as _create

    return _create(logdir, **kw)


def serve(logdir, **kw):
    from .app import serve as _serve

    return _serve(logdir, **kw)
