# physics_diffusion_enrichment

**Paper:** Data Enrichment for Symbolic Regression Using Diffusion Models (PhysLDM)  
**Identifier:** arXiv:2606.00988v1  
**Supplied PDF:** `2606.00988v1.pdf`  
**Original code:** https://github.com/simondereuver/PGDM (commit not pinned)  
**Licence/access:** arXiv preprint; code license not yet checked  
**Data:** simulated heat conduction, Navier-Stokes and moving-mass gravitational potential fields

## Status

Implementation: **8 of 11 audit items demonstrated** (D2 VAE, D5 corrector network and D11 PySR remain partial). Reproduction: **smoke passed** (heat 2-D and Navier–Stokes, N = 4); the paper recipe (`study.yaml`: sparsity and synthetic-only studies on three tracks, 30 sequences × 5 seeds) is specified and plans.

## Implemented

| Paper element | Here |
|---|---|
| Heat track (Fourier's law) | `heat_fourier_2d` + `diffusion/heat_fourier` |
| Navier–Stokes track (v-momentum) | `navier_stokes_2d` + `diffusion/navier_stokes` (periodic pseudo-spectral box) |
| Moving-mass gravity track (`−Gm/Φ`) | `moving_mass_potential` + `diffusion/gravity_potential` (soft-argmin source) |
| Multi-channel generation | channel-scaled joint PCA encoder; interpolation-anchored EDM denoiser |
| Trained corrector (Algorithm 1) | ridge latent corrector fitted on cached decoded library completions |
| Physics stage of the corrector | NS: Leray projection + pressure Poisson; gravity: single-mass trajectory fit; heat: none (trained stage only) |
| Table 5 physical validity | `physics_validity` metrics per track, also on the ground truth (`reference` split) |
| Table 2 SR settings | per-engine budgets and options in `study.yaml` |

Deviations: PCA instead of the 3-D VAE, MLP denoiser instead of the 3-D U-Net, linear latent corrector instead of the 3-D residual network (no torch extra yet); Navier–Stokes in a periodic box, not the obstacle flow on a MAC grid; CPU grids of 16–32 cells (paper 128); an extra linear-interpolation baseline arm. In the CPU toy, interpolation reconstructs the slowly varying heat and NS fields better than the LDM (field NMSE), so the paper's LDM advantage is not expected at this scale.

## Files

- `smoke.yaml` - smoke recipe (declares required components)
- `study.yaml` - reference/paper recipe
- `data_manifest.yaml` - data sources
- `environment.lock` - pinned paper environment (not yet pinned)
- `reports/` - table and figure mappings

`srdiscovery reproduce papers/physics_diffusion_enrichment --profile smoke --output runs/physics_diffusion_enrichment` exits 0 and writes the study run under `<output>/run` plus `reproduction_status.json`. Its headline values are pinned in `tests/golden/smoke_metrics.json` and checked by `srdiscovery verify-smoke`.
