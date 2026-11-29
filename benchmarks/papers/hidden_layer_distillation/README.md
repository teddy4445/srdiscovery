# hidden_layer_distillation

**Paper:** Interpretable knowledge distillation via symbolic regression for feedforward neural networks  
**Identifier:** 10.1007/s00521-026-12067-2  
**Supplied PDF:** `distillation_sr_nn.pdf`  
**Original code:** not stated as public  
**Licence/access:** article CC BY 4.0  
**Data:** 20 public tabular datasets (appendix); versions not pinned

## Status

Implementation: **6 of 8 audit items demonstrated** (N6 datasets and N8 PySR remain partial). Reproduction: **smoke passed** (Friedman #1, 6×4 MLP); the paper recipe (`study.yaml`: main, substitute, lr) is specified.

## Implemented

| Paper element | Here |
|---|---|
| MLP 2×32 ReLU, Adam lr 0.2, batch 128, 300 epochs | teacher options in `study.yaml`; `lr` study compares 0.2 with 0.01 |
| 10 random 70/30 splits | `seeds: 10`, 56/14/30 split |
| gplearn, Feyn (complexity 20), PySR | gplearn adapter, `feyn` engine, PySR options (not run yet) |
| Datasets | OpenML 560, 562, 574 via SHA-256-pinned PMLB mirrors; 20-table PMLB substitute suite |
| Wilcoxon signed-rank by dataset and seed | paired tests in study reports |

Not yet obtained: OpenML 8, 507, 549, 550, 45103 and the Materials Benchmark tables (Yin, Su, Matbench, Koya, Huang, Bachir); they are listed as missing inputs in `data_manifest.yaml`.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/hidden_layer_distillation --profile smoke --output runs/hidden_layer_distillation` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
