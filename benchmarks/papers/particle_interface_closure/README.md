# particle_interface_closure

**Paper:** Physics-informed symbolic regression reveals a delayed oscillatory closure for particle-interface dynamics  
**Identifier:** 10.1088/2632-2153/ae9c8b  
**Supplied PDF:** `teddy_alex_p.pdf`  
**Original code:** not stated as public  
**Licence/access:** article open access (check exact licence); data restricted  
**Data:** measured trajectories are commercially sensitive; available on reasonable request only

## Status

Implementation: **partial** (closure search, penalties, admissibility, calibration and Abaid baseline on the synthetic family; selection currently loses to the baseline). Reproduction: **smoke passed** on the synthetic fixture; measured data restricted.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/particle_interface_closure --profile smoke --output runs/particle_interface_closure` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
