# ried

**Paper:** Symbolic Regression Reconstruction Under Partial Observability (RIED)  
**Identifier:** manuscript (supplied PDF; no DOI)  
**Supplied PDF:** `Gilad_master___Symbolic_Regression_Reconstruction_Under_Partial_Observability.pdf`  
**Original code:** supplementary code referenced by the manuscript (not in hand)  
**Licence/access:** unknown  
**Data:** all data generated from the supplementary code

## Status

Implementation: **13 of 15 audit items demonstrated** (R7 GRU encoder and R9 PySR remain partial). Reproduction: **smoke passed** (ball drop, Cd hidden: observed-only, UKF and gated-encoder arms with appendix-cost latent elimination, clean-encoder noise protocol); the paper recipe (`study.yaml`, 20 studies) is specified and plans, not run at paper scale.

## Implemented

| Paper element | Here |
|---|---|
| Ball drop, damped pendulum, collision (Table 2 ranges) | `ried_ball_drop`, `ried_damped_pendulum`, `ried_collision`; `benchmarks/problems/ried/*` |
| Lorenz and logistic-map appendix | `ried_lorenz`, `ried_logistic_map` (stable / periodic / chaotic, FTLE filter) |
| UKF and PINN reconstructors for every hidden quantity | declared physics models `ried_pendulum`, `ried_ball_drop`; hidden set taken from the trial's mask |
| Backward latent elimination, appendix cost | `latent_selection: {cost: appendix}` (`J = MAE/s_y + 0.01C/20 + 0.01\|A\|`, improvement 0.005) |
| Noise robustness, Table 7 | `encoder_training: clean` (frozen clean-trained encoder, clean test targets) |
| Sample size and hyperparameters, Fig. 8 | `train_fraction` axis; `variant` axis over reconstructor options |
| Tolerance δ/δ0, Table 6 | `tolerance_*` studies (variants over δ) |
| Representative masks, Table 8 | `tools/ried_representative_masks.py` → `representative_masks.json` (the collision picks match the paper) |
| SR settings, Table 2 | gplearn, PySR and SINDy (with exp/log/sin/cos/√\|·\| library) options in `study.yaml` |

Deviations: generators reconstructed from Table 2 (supplementary code not in hand); pendulum observed to t = 20 s rather than the 1e-6 convergence stop; the gated encoder is an autograd MLP (paper: GRU); HMM/GMM use diagonal covariances (paper: full); the PINN reference is per-trajectory and weak on long oscillatory pendulum runs.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/ried --profile smoke --output runs/ried` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
