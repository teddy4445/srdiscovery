# boosting_distillation

**Paper:** Follow the Forest Trail: Distillation by Gradient Boosting Models to Enhance Symbolic Regression Performance  
**Identifier:** 10.1109/ACCESS.2026.3657793  
**Supplied PDF:** `gbm_to_sr.pdf`  
**Original code:** available upon request (not in hand)  
**Licence/access:** article CC BY-NC-ND 4.0; code unknown  
**Data:** wildfire danger index + 10 UCI/Kaggle regression datasets (versions not pinned)

## Status

Implementation: **6 of 8 audit items demonstrated** (B5 PySR and B6 unreachable datasets remain partial). Reproduction: **smoke passed** (Friedman #1, k-NN teacher, response surfaces); the paper recipe (`study.yaml`: main, teacher_time, teachers) is specified.

## Implemented

| Paper element | Here |
|---|---|
| XGBoost teacher tuned by TPOT (15 min; 1/5/10/20) | `xgboost_tpot` teacher (TPOT 1.x, XGBRegressor search space, in-process Dask client) |
| QLattice / Feyn student | `feyn` engine (QLattice `auto_run`, SymPy export, parity checked) |
| Datasets | `tabular_file` generator; Wine Quality red/white via SHA-256-pinned PMLB mirrors (`srdiscovery fetch papers/boosting_distillation --dest data`); 10-table PMLB substitute suite |
| 50 repeated 80/20 splits | `seeds: 50`, 64/16/20 split (validation carved from the 80%) |
| Response surfaces (Fig. 2) | `response_surface: true` (teacher, student and direct-SR surfaces over the two most important features) |

Not yet obtained: the wildfire danger index (not public) and the Kaggle/UCI tables (mobile price, bike rental, car emissions, forest fires, medical cost, real estate, advertising, concrete); they are listed as missing inputs in `data_manifest.yaml`. Trials on a missing table are recorded as unavailable with the fetch command.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/boosting_distillation --profile smoke --output runs/boosting_distillation` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
