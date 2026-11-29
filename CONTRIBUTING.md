# Contributing

```bash
uv sync --all-packages --extra dev
uv run ruff check .
uv run pytest -q tests                 # library
uv run pytest -q benchmarks/tests      # srbench
uv run srbench verify-smoke --strict
```

- **Library vs benchmarks.** `src/srdiscovery/` holds reusable capabilities only, named
  for what they do (e.g. `partial_observability`, not a paper name); cite the source
  paper in the docstring. Generic problems go in `src/srdiscovery/systems/problems/`.
  Paper-specific generators, problems, compatibility shims and recipes go in
  `benchmarks/` (`srbench`). The library must never import `srbench`; library tests must
  pass with `SRDISCOVERY_NO_EXTENSIONS=1`.
- Smoke tests must be deterministic: use generation/evaluation budgets, never wall time.
- New engines register under the `srdiscovery.engines` entry point and must pass
  `tests/contracts/test_engine_contract.py` (capabilities, coupling mode, export parity).
- Feature provenance in `benchmarks/docs/status.md` only moves with test or run evidence.
- Do not commit datasets, checkpoints or run outputs (`runs/` is ignored).
