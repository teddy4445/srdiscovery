# scimed

**Paper:** A computational framework for physics-informed symbolic regression with straightforward integration of domain knowledge (SciMED)  
**Identifier:** 10.1038/s41598-023-28328-2  
**Supplied PDF:** `liron_simon.pdf`  
**Original code:** https://github.com/LironSimon/SciMED (fetched by path; files pinned by SHA-256 in `original_code.md`)  
**Licence/access:** article CC BY 4.0; original code MIT  
**Data:** synthetic; experiments A–D use generators ported from the original code, experiment E is reconstructed from Table 3 (`original_code.md`)

## Status

Implementation: **partial** (mechanisms demonstrated; see the audit). Reproduction: **smoke passed** on a public or reconstructed fixture (not a reproduction of published results). See `benchmarks/docs/status.md` and `benchmarks/docs/paper_coverage_audit.md`.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/scimed --profile smoke --output runs/scimed` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
