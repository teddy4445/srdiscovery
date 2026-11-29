# llm_guided_sr

**Paper:** Knowledge integration for physics-informed symbolic regression using pre-trained large language models  
**Identifier:** 10.1038/s41598-026-35327-6  
**Supplied PDF:** `llm_sr.pdf`  
**Original code:** https://github.com/bilgesi/SR-LLM-Integration (fetched by path; files pinned by SHA-256 in `original_code.md`)  
**Licence/access:** article CC BY 4.0; original code Apache-2.0  
**Data:** synthetic; generators ported from the original code (`llm_sr/ball_drop`, `shm`, `wave`)

## Status

Implementation: **partial** (mechanisms demonstrated; see the audit). Reproduction: **smoke passed** on a public or reconstructed fixture (not a reproduction of published results). See `benchmarks/docs/status.md` and `benchmarks/docs/paper_coverage_audit.md`.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/llm_guided_sr --profile smoke --output runs/llm_guided_sr` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
