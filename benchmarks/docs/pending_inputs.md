# Pending inputs

Items the repository cannot supply itself. Each entry says what is missing, which audit
rows it blocks, and how it will be recorded once it arrives. Teddy Lazebnik (co-author on
all eight papers) will add the original code and data; the request drafts below are for
co-authors who hold specific pieces.

| # | Paper | Missing input | Blocks (audit IDs) | Where it goes when supplied |
|---|---|---|---|---|
| 1 | graph_spatiotemporal_sr | original code; the authors' generators (the ten systems are **reconstructed** from Table 2, with distractors); baseline implementations (EQL, DSR, GP-SR, Symbolic PINN, FLEXPDE-SR); answers to: noise scale (σ² = 1% of mean?), Student-t ν / outlier p, σout / drift shape, data-efficiency reading (fractions vs K = 200–1000), symmetry groups per system, GCN widths, Table 2 vs Table 5 system list | G7, G8 (and verification of G6, G9–G11) | `papers/graph_spatiotemporal_sr/original/` + `data_manifest.yaml` SHA-256; constants in `benchmarks/catalog.py` |
| 2 | physics_diffusion_enrichment | PGDM commit hash, trained VAE/LDM/corrector checkpoints, Navier–Stokes and moving-mass data | D2, D6, D9–D10 | pin commit in `environment.lock`; checkpoints via manifest (not in git) |
| 3 | particle_interface_closure | restricted water–salt and water–glycerol trajectories | P-rows marked *restricted* | outside git; `data_manifest.yaml` records access route and checksums |
| 4 | ried | supplementary generators/estimators (generators **reconstructed** from Table 2); which latent tolerance (0.05 vs 0.005) the main tables used; the paper's reconstructor hyperparameter grid (Fig. 8B); the representative ball-drop/pendulum masks (collision matches Table 8) | verification of R1, R13–R15 | `papers/ried/original/`; `DELTA_VARIANTS` already names both |
| 5 | scimed | ~~original constants~~ **resolved**: ported from the original repository (`papers/scimed/original_code.md`). Still open: the commit hash, and the experiment-E generator, which the repository does not contain | S7 | pin the commit in `papers/scimed/environment.lock` |
| 6 | llm_guided_sr | real-model scores (not run yet); pinned model revisions. Prompt templates and generators **resolved** (ported from the original repository) | L3, L6 | new replay fixture with model revision |
| 7 | boosting_distillation / hidden_layer_distillation | the wildfire danger index; the Kaggle/UCI tables (mobile price, bike rental, car emissions, forest fires, medical cost, real estate, advertising, concrete); OpenML 8/507/549/550/45103 and the Materials Benchmark tables (not yet mirrored); confirmation of the MLP lr 0.2. Wine Quality and OpenML 560/562/574 are **resolved** (PMLB mirrors, SHA-256 pinned) | B6, N6 | add url + sha256 to the recipe's `data_manifest.yaml` and a `tabular/<name>` problem |
| 8 | all | licence of each original code base | provenance | `papers/*/README.md` licence line |

## Not yet exercised with real backends

- **PySR**: needs Julia. The adapter is contract-tested with a stub; the
  `integrations/pysr` CI job installs Julia and runs it for real.
- **LLM weights** (Hugging Face): `HeuristicProvider` + replay fixtures stand in; the
  scorer, cache and replay paths are real. Record real-model fixtures with
  `benchmarks/tools/record_llm_fixture.py --provider transformers`.
- **PyTorch**: CPU reference networks use `autograd`; paper-scale models belong behind a
  `torch` extra.

## Request drafts

**To a co-author holding original code (graph, RIED, PGDM):**

> Subject: sr-ecosystem — original code for <paper>
>
> Hi <name>, we are packaging the eight SR papers into one open-source library
> (srdiscovery, MIT). The <paper> workflow is implemented and smoke-tested on synthetic
> data, but to mark it *verified* we need the original code at the commit used for the
> tables (or a tarball), plus <specific generators/checkpoints>. We will record the commit
> hash and checksums and keep the licence you choose for that code. Restricted data can
> stay off-repo; we only record how to request it. Could you share it, or point me to
> who has it? Thanks, Teddy

**To the data owner of restricted trajectories (particle–interface):**

> Subject: access route for the particle–interface trajectories
>
> Hi <name>, the closure workflow in srdiscovery runs on a public synthetic fixture.
> To reproduce the paper tables we would run it on the restricted water–salt and
> water–glycerol trajectories locally, without publishing the data. Could you confirm
> the access procedure and the file versions (we will record SHA-256 checksums only)?
> Thanks, Teddy
